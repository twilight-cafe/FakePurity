---
title: Commands
description: The eleven commands, their options, and the shapes they return.
---

The command surface is eleven commands behind one envelope. The rules that apply
to all of them — name binding, aliases, warnings, `scope_workspace`, response
metadata — are defined once in `contract/commands.json`; this page documents what
each command does and which options it accepts.

| Command | Scope | Python-specific notes |
|---|---|---|
| `version` | — | adds `python` (interpreter version) to the full form |
| `config` | — | same entries and sources |
| `config-set` | — | same file semantics |
| `diagnose` / `doctor` | — | checks the data root, workspaces, workspace service and event hub |
| `settings` | yes | same `meta/settings.json` document, stored verbatim; `search.enabled` is a console-side switch only |
| `workspace` | — | same actions |
| `preprocess` | yes | **Python** steps, not Python |
| `train` | yes | adds `sklearn`; stricter parameter validation |
| `hyper-search` | yes | same seven strategies |
| `commit` | yes | same modes plus `uncommit` |
| `infer` | yes | same two input sources |

## `version`

```json
{"command":"version","args":{"short":true}}
→ {"ok":true,"data":{"version":"1.0.0"}}
```

Full form: `version`, `build`, `major`, `minor`, `patch`, `python`, `text`.

## `config` and `config-set`

`config` takes an optional positional `key`; without it, `entries[]` lists every
setting with `source`. `config-set` takes `set` (`string-list`, required) and
writes to the file the configuration was read from, then reloads in place.

```json
{"command":"config-set","args":{"set":["logging.level=debug"]}}
→ {"ok":true,"data":{"file":"…/config/fakedream.json",
                     "applied":[{"key":"logging.level","value":"debug"}]}}
```

Unknown key → `kNotFound`; value outside the declared range → `kInvalidArgument`.

## `diagnose`

No arguments. `checks[]` covers version, command context, data root, workspaces,
workspace service and event channel; `data.ok` is the conjunction. It does not
probe PyTorch or CUDA — a missing GPU surfaces when a `torch` model is actually
trained.

## `workspace`

`action` (positional, default `list`) and `name` (positional, default
`default`), plus `description`, `target`, `if_exists`, `refresh`, `force`.

Actions: `create`/`new`, `copy`/`duplicate`/`clone`, `list`/`ls`, `show`/`info`,
`context`, `inventory`/`files`, `refresh`, `remove`/`rm`/`delete`.

`action=copy` requires `target=<new workspace name>` and clones the whole
workspace directory: uploaded data, preprocessing state, the hand-off database,
models, evaluations, inference inputs/results, scripts, logs and
`meta/settings.json`. The copy gets a fresh name/timestamp in
`meta/workspace.json`; the source is untouched. Copying a workspace with a
running job or symbolic links, onto itself, or onto an existing workspace is a
conflict.

## `preprocess`

The option set is:
`action`, `source`, `source_table`, `schema`, `on_unknown`, `unknown_value`,
`steps`, `label`, `ids`, `ignored`, `seed`, `max_rows`, `delimiter`,
`null_token`, `kind`.

`action` is `run`, `plan` or `catalog`. There is one chain, not separate split and
transform stages; the chain must contain exactly one `split` flow and the
`window` flow must precede it. Every run re-reads the uploaded source and
replaces the previous hand-off.

The flow language is:

```json
{"type":"python","script":"smooth.py","params":{"window":5}}
{"type":"python","source":"def run(ctx, df):\n    return df","params":{}}
```

- `script` names a file in `meta/scripts/*.py`; `source` is inline code. Giving
  both is `kInvalidArgument`.
- `entry` defaults to `run`; the function receives a pandas DataFrame.
- Built-in and pandas flows are `{"type":"sort","params":{...}}` and
  `{"type":"pandas","op":"query","params":{...}}`; the special split flow is
  `{"type":"split","params":{"split":{...}}}` and the window flow is
  `{"type":"window","params":{"n":3}}`.

See [Preprocessing and scripts](/python/preprocessing/) for the `ctx` contract,
the pandas runtime and the sandbox.

## `train`

| Option | Type | Default | Meaning |
|---|---|---|---|
| `action` | string | `run` | `run` or `catalog` |
| `library` | string | — | `sklearn`, `lightgbm`, `xgboost`, `torch` |
| `algorithm` | string | — | e.g. `logistic_regression`, `gbdt`, `lstm` |
| `params` | json | `{}` | **strict**: unknown keys are rejected |
| `algorithms` | json | — | batch form `[{library,algorithm,params}]` |
| `seed` | integer | `0` | random seed |
| `threads` | integer | `0` | `0` = configured thread count |
| `device` | string | `auto` | `auto`, `cpu`, `cuda` |

```json
{"command":"train","args":{"workspace":"demo","library":"sklearn",
                           "algorithm":"logistic_regression","seed":1}}
```

Supported algorithms:

| Library | Algorithms |
|---|---|
| `sklearn` | `logistic_regression`, `lmt`, `lmt_leaf`, `knn`, `decision_tree`, `random_forest`, `extra_trees`, `gradient_boosting`, `naive_bayes`, `mlp`, `svm` |
| `lightgbm` | `gbdt`, `dart` |
| `xgboost` | `gbdt` |
| `torch` | `lstm`, `gru`, `transformer`, `mamba`, `xlstm` |

`params` is validated against the declared parameter list (`strict=True`): an
unknown key is a 400 that names the algorithm, not a silently ignored option.
Parameter tables are in [Training backends](/python/training/).

Response: `stage`, `applied_job`, `trained_job`, `seed`, `threads`, `device`,
`rows{}`, `labels[]`, `models[]`, `model`, `text`. Each model carries `hash`,
`library`, `algorithm`, `path`, `format`, `bytes`, `params`, `resolved`, `rows`,
`labels`, `features`, `metrics`, `duration_ms`.

## `hyper-search`

`action`, `library`, `algorithm`, `strategy`, `space`, `trials`, `metric`,
`options`, `time_limit_seconds`, `seed`, `threads`, `device`; `options` is
validated on entry against the algorithm's parameter schema.

```json
{"command":"hyper-search","args":{
  "workspace":"demo","library":"torch","algorithm":"transformer",
  "strategy":"annealing-multi","trials":24,
  "space":{"hidden_size":{"min":16,"max":128,"step":16}}}}
```

`metric` defaults to `balanced_accuracy`. `log_loss` is minimised; every other
metric is maximised. Only the winner is persisted, with `is_best=true`.

## `commit`

`mode` (`hashes`/`best`/`all`/`filter`/`uncommit`), `model_hashes`,
`filter_expression`. `uncommit` withdraws the selected committed hashes and
returns `uncommitted` plus the remaining `committed_count`; a hash that is
already uncommitted is a conflict. Deleting is a separate HTTP call:
`DELETE /v1/workspaces/:name/models/:hash` removes an uncommitted model and its
evaluation sidecar; a committed model is refused with `409` until it is
withdrawn.
The filter grammar is one comparison with an optional split prefix, defaulting to
`verify`:

```text
test.accuracy >= 0.6
verify.f1_macro > 0.5
log_loss < 0.4
```

## `infer`

`input_file` (absolute, inside this workspace's `data/` or `infer/data/`) or
`table` (`train`/`verify`/`test`), exactly one; `model_hashes`,
`voting_strategy` (`single`/`majority`/`weighted_average`), `weights`,
`teacher_forcing`, and `retrain_every_days` / `retrain_include_train` /
`retrain_include_verify` for rolling retraining while scoring a labeled
`table=test`.

```json
{"command":"infer","args":{"workspace":"demo","table":"test",
                           "voting_strategy":"weighted_average","weights":[2,1]}}
```

Voting: `majority` is one vote per model label,
`weighted_average` is the same tally with weights (falling back to majority when
no positive weight is supplied), ties keep the first model's label.
