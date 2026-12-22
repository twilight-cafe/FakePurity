---
title: Inference
description: Scoring a split or an uploaded file, replaying the preprocessing chain, teacher forcing, rolling retraining, voting and the result file.
---

`infer` writes every input column plus one appended `model_prediction` column.
The run is content-addressed, so the same input and models reproduce the same
result hash.

## Choosing the input

Exactly one of `input_file` and `table`:

| Option | Rules |
|---|---|
| `table` | `train`, `verify` or `test` from the hand-off database; already windowed |
| `input_file` | an **absolute** path inside this workspace's `data/` or `infer/data/` |

Both or neither is `kInvalidArgument`. A relative path is rejected as ambiguous.
The allowed directories are resolved and compared after symlink resolution, so a
path that merely looks like it is inside `data/` is not accepted.

An input that already contains `model_prediction` is refused: scoring a result
file would otherwise look like a legitimate second run.

## Replaying the chain

For `input_file` the step chain recorded **with each model** runs again on the
new rows, with the state fitted during training. A model keeps this plan in its
model envelope, so re-preprocessing the workspace later does not change how an
existing model reads new data. Models that share a plan share one replay.

- `fill_missing`, `clip_outliers`, `scale` and `encode` reuse the stored
  statistics;
- Python steps run again in the sandbox with the recorded `ctx.state`;
- the window is rebuilt with the same `window` and `label_history` settings;
- the first `N-1` rows have no history and are filled from the first row.

That is why a model file carries the column mapping: inference never re-infers a
type, an encoder or a fill value from the new data.

`table` input is different: the split was produced by the workspace's **current**
recipe. If a model was trained with another recipe, the run is rejected with
`kInvalidArgument`; upload the raw data or retrain on the current recipe.
Models trained with different recipes cannot be merged by voting (except with
`voting_strategy=single`), and their replayed plans must produce the same number
of rows so predictions stay aligned.

Missing feature columns fail with `kInferenceFailed`, and the message lists them.
A windowed model additionally needs `window` rows; a shorter file is padded, not
rejected.

## Models

`model_hashes` selects the models. Every hash must name a **committed** model;
an uncommitted hash is `kInvalidArgument` even when it is listed explicitly.
Without `model_hashes`, every committed model is used. An empty committed set
means there is nothing to run — `commit` first.

```json
{"command":"infer","args":{"workspace":"demo","input_file":"D:/…/infer/data/9f8e….csv",
                           "model_hashes":["a1b2…","c3d4…"],
                           "voting_strategy":"weighted_average",
                           "weights":{"a1b2…":2.0,"c3d4…":1.0}}}
```

## Teacher forcing

Window features include the label history. `teacher_forcing` decides what goes
there:

| Value | History |
|---|---|
| `true` (default) | the real labels in the input; without a label column it degrades to autoregressive |
| `false` | the model's own predictions; the first row uses the first vocabulary entry as a placeholder |

With `false`, each row is predicted from previous **predictions**, which is the
only honest way to forecast a sequence where future labels do not exist.

## Rolling retraining while scoring

`infer` can retrain the selected models as it walks through a labeled test split:

| Option | Default | Meaning |
|---|---|---|
| `retrain_every_days` | `0` | `0` disables it; `1`–`3650` groups the test split into calendar-day blocks of that width |
| `retrain_include_train` | `true` | include the train split in every refit |
| `retrain_include_verify` | `true` | include the verify split in every refit |

```json
{"command":"infer","args":{"workspace":"demo","table":"test",
                           "voting_strategy":"weighted_average",
                           "retrain_every_days":30,
                           "retrain_include_train":true,
                           "retrain_include_verify":true}}
```

- Rolling retraining only accepts `table=test` with labels; `input_file`, other
  splits, or both split flags `false` are `kInvalidArgument`.
- If the table has a date column named `date` (case-insensitive) or exactly one
  `datetime` column, it groups by calendar days. A window flow expands it to
  `date_0 … date_{n-1}`; the last position, which is the current row of the
  window, is used. Unreadable dates are rejected rather than skipped. Without a
  date column, rows are processed in their existing order, every N rows per
  block; `retrain.date_column` is then an empty string.
- Every block refits each model with its saved algorithm, parameters and label
  vocabulary on the selected train/verify history **plus test rows before the
  block starts**, then predicts only its own block. The block itself is never in
  its training set.
- A block with no usable history, or without every class in the vocabulary,
  falls back to the committed model for that block. The saved model files are
  never rewritten.
- Prediction columns from the refits are merged with the usual `voting_strategy`
  and written to one result file. The response adds:

```json
{"retrain":{"every_days":30,"include_train":true,"include_verify":true,
            "date_column":"date","blocks":4}}
```

`torch` models and the sklearn `previous` model cannot be retrained this way;
their state is not described by the saved algorithm and parameters.

Inference writes its stages — model loading, the scored input, each model,
every retraining block and the final vote — to the job NDJSON and the event
stream, so a client can show progress while the request is still running.

## Voting

| Strategy | Behaviour |
|---|---|
| `single` | predictions of the first model |
| `majority` | one vote per model for its label; highest tally wins; ties keep the first model's label |
| `weighted_average` | the same tally with `weights`; falls back to majority when no positive weight is given |

`weights` accepts an array aligned with `model_hashes` or a `{hash: weight}`
object. This is weighted voting over labels, not an average of probability
vectors.

## Result

```text
infer/result/<sha256>.csv
```

```json
{"stage":"scored",
 "result_hash":"9f8e…","input_hash":"5a5a…","input_name":"handoff:test",
 "row_count":15,
 "columns":["date","open","close","volume","model_prediction"],
 "model_hashes":["a1b2…","c3d4…"],
 "voting_strategy":"weighted_average",
 "weights":{"a1b2…":2.0,"c3d4…":1.0},
 "retrain":{"every_days":30,"include_train":true,"include_verify":true,
            "date_column":"date","blocks":4},
 "result_path":"…/infer/result/9f8e….csv",
 "text":"…"}
```

`retrain` is `null` when the option is off.

- `input_name` is `handoff:<split>` for a table, otherwise the original upload
  name (looked up by content hash in `meta/uploads.json`).
- `columns` preserves the input order and appends `model_prediction` last.
- Values are written as read; the CSV is for inspection and for the next stage,
  not a typed interchange format.

## Read-only views

| Route | Content |
|---|---|
| `/inferences` | one row per run: result and input hash, input name, model hash, row count, columns, weights, file existence |
| `/inferences/:hash` | the result CSV paged as text rows, plus a `summary` with whole-file prediction counts and, when the input carries the hand-off label, accuracy/balanced accuracy/macro precision/recall/F1/MCC/Kappa and a confusion matrix |
| `/models` | model rows with per-split metrics and `file.exists` |
| `/models/:hash/evaluation` | per-row training-time predictions for one split |
| `/handoff` | the raw rows of a split |
| `/dataset` | a probe of an uploaded dataset (kinds, distinct values, null counts) |

## Deleting unsaved models

An uncommitted model — for example a search trial or a training run that was
never committed — can be removed with:

```text
DELETE /v1/workspaces/:name/models/:hash
```

The model file and its evaluation sidecar are deleted, and the response reports
the removed files and the remaining model count. A committed model is refused
with `409`; withdraw it first, then delete it.

## Reproducibility

Result hash = SHA-256 of the result content. Same hand-off or uploaded bytes, same
models, same strategy and weights → same hash, so a repeated run is a no-op and a
result can be referenced without copying the file.

The one caveat is the same as for training: bit-identical floating point across
different BLAS builds is not promised. On one build, a rerun is reproducible; the
tests rely on that.
