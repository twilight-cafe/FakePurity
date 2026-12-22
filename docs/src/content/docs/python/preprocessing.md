---
title: Preprocessing
description: The single-stage preprocessing flow chain, its built-in flows and the sandboxed Python runtime.
---

Preprocessing is one request, one chain and one result. `preprocess action=run` starts from the
uploaded file every time, executes `steps` in order and writes a single
`preprocessed/handoff.sqlite` with `train`, `verify` and — when requested — `test`.

There is no separate split stage and no reusable `staged.sqlite`. Changing the configuration and
running again re-reads `data/<source>` and atomically replaces the previous hand-off; old
`split.json` / `staged.sqlite` artefacts are deleted.

## The chain

```json
{
  "workspace": "demo",
  "source": "prices.csv",
  "label": "next_day_up",
  "steps": [
    {"type": "sort", "params": {"by": ["date", "symbol"]}},
    {"type": "window", "params": {"n": 3}},
    {"type": "split", "params": {"split": {"by": "random", "train": 0.7, "verify": 0.15, "test": 0.15}}}
  ]
}
```

* Exactly one `split` flow is required.
* The `window` flow must appear before the split; placing it after returns `kInvalidArgument`.
* Flows after the split run once per output table (`train` / `verify` / `test`).
* `action=plan` runs the same validation and flow chain without writing anything.
* `action=catalog` returns the categorised flow library, pandas operations, recipes and the last
  column mapping.

## Split flow

The split is a special flow that turns one input table into two or three output tables.

```json
{"type":"split","params":{"split":{"by":"random","train":0.7,"verify":0.3}}}
```

Only `train` and `verify` are mandatory. Add a `test` share (or a `test` assignment in a column
split) to write three tables; `"test": false` at the flow level explicitly disables the third table.
Supported modes are `column`, `random`, `stratified`, `time` and `group`. A column split drops the
split column from every output, and a windowed column is resolved to its last window position.

## Sliding-window flow

```json
{"type":"window","params":{"n":3}}
```

Every `n` consecutive rows become one row. Each non-label column becomes
`<name>_0 … <name>_{n-1}` (0 is the earliest row); the pipeline label column keeps its name and
carries the value of the last row in the window. A dataset with `m` rows produces `m - n + 1` rows.

## Built-in flows

The catalogue groups every built-in by category (`columns`, `rows`, `missing`, `numeric`, `text`,
`datetime`, `window`, `group`, `encode`, `select`, `sample`, `finance`) and publishes each flow's
typed parameters, so the console can render the editors and the host can validate the same document.
The full table is available from `preprocess action=catalog`; the same flows are the ones listed in
the API reference.

### Auxiliary CSV joins

`merge_aux` reads a second dataset from the same workspace `data/` directory and joins it to the
primary table. The parent process reads it with the same CSV/SQLite reader as the source and writes
it into the job directory, so the worker never needs a workspace path. The step supports exact
`left` joins and time-ordered `asof` joins, optional forward fill, an explicit row shift, column
selection and collisions that are rejected instead of overwritten.

Its `features` list runs on the auxiliary table *before* the join, at the auxiliary table's native
frequency. Four operators are available: `rolling_z`, `moving_mean`, `change` and `combine`. This
keeps monthly macro z-scores on monthly prints instead of on the forward-filled daily panel, while a
daily news moving average stays on daily rows.

### Finance features

The `finance` category carries a `subcategories` list and every step declares its `subcategory`:

| Subcategory | Steps |
|---|---|
| `price_action` | OHLC cleaning, upper/lower shadow, close position, intraday return, overnight gap, range ratio, candle body ratio |
| `trend` | single and multi-horizon returns, moving-average distance, Bollinger position, MACD histogram, rolling drawdown, N-day range position, consecutive up/down streak |
| `volatility` | rolling volatility, ATR percentage, RSI, return z-score |
| `volume` | volume ratio at several windows, turnover ratio, average trade size, log trade-size z-score, VWAP deviation, volume z-score, Amihud illiquidity |
| `sentiment` | news-score z-score, log news count |

All rolling calculations use only the current row and earlier rows. A step takes
explicit source columns and writes one new numeric column; the optional `output`
parameter renames it, and an existing target column is rejected rather than
overwritten.

The `finance_daily` recipe is a complete daily-bar scheme:

1. sort by `date` and forward-fill price/volume/turnover gaps;
2. coerce OHLC to numbers, repair impossible high/low values and drop invalid rows;
3. derive the price-action (including the candle body ratio), cross-day
   return/trend, multi-window volatility and volume, range-position and streak
   features;
4. replace the drifting raw average trade size with the 60-day z-score of
   `log(turnover / volume)`;
5. drop the raw price, volume, turnover, existing return and `split` columns;
6. keep `date` but mark it `ignored`, so training does not see it while rolling
   retraining can still find the timeline;
7. split by time on `date`;
8. winsorize the features with bounds learned on the training split, then
   robust-scale them except for `vwap_ratio`, which uses a training-fitted
   `rank_gauss` quantile mapping.

The cross-day block covers 1/5/20-day returns, 5/20-day volatility, 5/20-day
volume ratios, a 20-day high-low range position, the signed consecutive
up/down streak, and 20-day drawdown. Every rolling window uses only the current
row and earlier rows.

`finance_daily_news` runs the same core chain and then adds the news-score
z-score, log news count and 1/5-day news-score lags; it requires the source to
provide `news_count` and `news_score_mean`. The core recipe uses the column names
of the bundled CSI 300 daily file (`volume_source_units`, `turnover_cny`). Edit
those step parameters when applying it to a table with different names.

The flow also introduces `mark_ignored` in the `columns` category: it keeps a
column in the tables and the hand-off but removes it from model features.

The rolling features assume one ordered time series. A panel with several
symbols should compute each symbol separately, or aggregate to one row per date
before these steps, so a window never mixes unrelated symbols.

`rolling_rank` turns each numeric column into a causal percentile rank. For row
`t` it ranks the current value (or the previous value when `include_current`
is false) inside the trailing `window`, with `min_periods` counting only the
non-missing observations; ties take their average rank and an under-filled
window stays missing. The output column is `<column><suffix>`, where `suffix`
defaults to `_rank<window>`. Because the rank needs the whole history, the step
must run before the split; the split gate rejects it after the split the same
way it rejects `window`.

`fit_on` decides where a fittable flow learns its state:

* `train` (default): fit on the training split, apply the state to every split;
* `split`: fit one state per split; inference replays the training state.

A fittable flow placed before the split still fits on the rows the fixed split
assigns to train, never on the verify/test rows it will later score. Moving
`fill_missing` or `clip_outliers` ahead of a `rolling_rank` therefore keeps their
statistics leak-free while letting the rank see the filled and winsorized series.

A scale-sensitive experiment places the built-in `scale` flow after the split:

```json
{"type":"scale","params":{"columns":["turnover","return_1d"],"method":"standard"}}
```

It learns the center and spread on train, applies them to verify/test, and stores
that state in the model's preprocessing plan, so inference uses the same
transformation. `method` accepts `standard`, `minmax`, `robust`, `log`, `power`
and `rank_gauss`; `rank_gauss` maps the training empirical ranks to normal
quantiles, which is the recommended treatment for a dimensionless ratio whose
distribution shape changes between periods. `logistic_regression`, `knn`, `mlp`
and `svm` no longer scale inside the estimator.

## pandas operations

Declarative pandas operations remain available as `{"type":"pandas","op":"query","params":{...}}`.
They are thin wrappers around one DataFrame/Series call and share the same category taxonomy as the
built-in flows, so a recipe can mix both.

## User Python scripts

Every flow may also be a Python script:

```json
{"type":"python","name":"my_step.py","params":{"factor":2}}
{"type":"python","source":"def run(ctx, df):\n    return df","params":{}}
```

`script` (or the `name` shorthand) points at a file in `meta/scripts/`; `source` is inline code.
The contract is `run(ctx, df) -> DataFrame`, with `pd` and `np` injected and imports forbidden.
`ctx` exposes `params`, `state`, `split`, `label`, `seed`, `columns`, `log`, `param`, `require`,
`random` and `hash`. `ctx.split` is `input` before the split, `train` / `verify` / `test` after it,
and `infer` during inference replay.

The sandbox is process-wide and installed before the first script runs: it denies network,
subprocesses, dynamic libraries and the modules that reach them, restricts reads to the job
directory and the Python installation, and limits writes to the job directory.

## Reading options

`source_table`, `delimiter`, `null_token`, `max_rows`, `kind`, `seed`, `on_unknown`,
`unknown_value`, `ids` and `ignored` work as before. `schema` is checked against the raw dataset
before the chain executes; `on_unknown` is carried into the hand-off for training and inference.

## Inference

`infer table=<split>` uses the already-preprocessed hand-off table. `infer input_file=<path>`
replays the recorded flow chain on the uploaded file, skipping the split flow, and then applies the
models. The window flow therefore expands a raw inference file exactly as it expanded training
data.
