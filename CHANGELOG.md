# Changelog

All notable changes to the FakePurity repository are recorded here.  Each package
keeps its own history in its own changelog; this file only tracks
repository-level changes.

## Causal rolling percentile rank

### Added

* **`rolling_rank`.** A new built-in flow ranks the current row (or the previous
  row with `include_current=false`) inside a trailing `window` using
  `rolling(...).rank(pct=True, method="average")`. `min_periods` counts only the
  non-missing observations, so an under-filled window stays missing; ties keep
  their average rank and a constant window maps to its middle percentile. The
  output is `<column><suffix>` (default suffix `_rank<window>`) and the flow is
  rejected after the split, like `window`, because it needs the whole history.
* **The four submitted workspaces use the valid-best rank schemes.** `submit_pure`
  adds six 250-row ranks (`min_periods=62`), `submit_news` adds four 40-row ranks
  (`min_periods=20`); both keep the fixed split and the 32-trial
  `balanced_accuracy` grid. `submit_macro` and `submit_all` keep their feature
  sets and select `C=0.0003` and `C=0.003` logistic regressions.

### Changed

* **A fittable flow placed before the split learns from the train rows.** The
  worker runs the fixed split first to identify the training rows, fits that
  step's state on them, and then applies the state to the full input. Moving
  `fill_missing` or `clip_outliers` ahead of `rolling_rank` no longer leaks
  verify/test statistics into the rank history.

## Logistic model trees

### Added

* **`sklearn/lmt` and `sklearn/lmt_leaf`.** Both share one CART partition.
  `lmt` joins one-hot leaf indicators into a single global logistic regression;
  `lmt_leaf` keeps one logistic regression per leaf and uses the parameters of
  the leaf a row reaches at inference. A single-class leaf keeps a Laplace
  smoothed class prior instead (`leaf_smoothing`, default 0.0). Both appear in
  `train action=catalog` with their complete parameter tables and are accepted
  by `hyper-search`, including `max_depth=0` (unlimited) and every `penalty`
  choice.

## Faster workspace navigation

### Changed

* **Workspace context and listing use cheap directory totals.** `context`, `list`
  and `stage` now walk each fixed directory once with `os.scandir` and keep only
  file counts and bytes. The old path built a full per-file inventory for every
  workspace and then walked it again for the counts, which made a large
  workspace take about 0.8 s to enter and 2.5 s to list. On the same data the
  new path is about 15 ms for a context and 30 ms for the full list.
* **The data page reads `GET /v1/workspaces/:name/files?target=data` instead of
  the full inventory.** Inventory still exists for callers that need every
  directory's file list, but the console no longer walks the model, evaluation
  and inference stores just to show the uploaded datasets.
* **Inventory scans are linear.** `directory_summary` and the blocking-file
  count use `os.walk`/`os.scandir` without building intermediate `Path` trees;
  a full inventory of the 5.5k-file featuregen clone dropped from about 1.6 s
  to about 0.3 s.
* **Symlinked entries, Windows junctions and non-regular files stay out of every
  count.** The cheap totals, the inventory list and the blocking-file count now
  require a regular file and skip symlinks and junction points, including a
  fixed directory that is itself a link; they agree with the delete guard and
  never report a size that resolves outside the workspace. An unreadable
  directory is skipped like `os.walk` does, instead of failing the whole
  workspace view.

## Report-driven finance preprocessing

### Added

* **`finance_body_ratio`.** The candle body ratio `|close - open| / close` is now
  a first-class price-action step, completing the report's eight single-day
  features instead of leaving it to a generic `assign` expression.
* **`finance_trade_size_zscore`.** A 60-day z-score of `log(turnover / volume)`
  replaces the raw average trade size, whose level drifts with the index level
  (the report measured a +2.21σ shift). `log=false` keeps the raw-ratio variant.
* **`scale method=rank_gauss`.** The train-fitted empirical rank is mapped to a
  normal quantile, so a dimensionless ratio whose distribution shape changes
  between periods can be stabilised without leakage. Unseen values saturate at
  the extreme training quantile.
* **`finance_daily` follows the report's P0 replacements.** The recipe adds the
  body ratio, swaps raw `avg_trade_size` for `trade_size_z`, and applies
  `rank_gauss` to `vwap_ratio` on top of the robust scaling of the other
  features.
* **The core daily recipe no longer requires news columns.** `finance_daily`
  now runs on a plain OHLCV/turnover file such as the bundled CSI 300 CSV. The
  news-score z-score, log news count and their 1/5-day lags moved to the new
  `finance_daily_news` recipe, which is the one that requires `news_count` and
  `news_score_mean`.
* **The daily recipe computes `ma_spread` from close.** It no longer reads the
  supplier's pre-computed `ma5_ratio` / `ma20_ratio`; two intermediate
  `finance_ma_ratio` steps derive them from `close` and are dropped after
  `ma_spread`, so a plain OHLCV file without supplier technical columns works.

All other effect-carrying schemes in the report (single-day OHLC shape, volume
and strength blocks, cross-day returns/trend/risk/path, `date_rolling`,
`date_lag`, and the four combination features) were already reproducible with
the built-in finance or pandas `assign` steps.

### Fixed

* **`rank_gauss` keeps repeated values centred.** Tied training values now take
  the average of their lower and upper rank instead of the upper edge, so a
  binary flag maps to symmetric quantiles, a clipped tail stays balanced around
  the median, and a constant column maps to `0` rather than to the top of its
  tie block. Infinite training values are left out of the learned rank order
  instead of shifting every finite value and writing `Infinity` into the saved
  state; such rows are scaled to `NaN` like any other unusable input.

## Workspace console improvements

### Changed

* **Preprocessing subcategories are folders.** Entering a category with
  declared subcategories now shows a second folder level; the script list appears
  only after entering a subcategory, with a back action to the subcategory list.
* **Hyper-parameter search budgets are per algorithm.** Every algorithm row has
  its own `trials` input and the plan stores `trials` with each algorithm. The
  top-level `trials` remains only as the default for new algorithms and for old
  documents. AI search configuration also returns one budget per algorithm.

## Model identity and evaluation ordering

### Changed

* **Model hashes include the training time.** The model envelope now stores a
  microsecond-resolution `trained_at` timestamp and a unique `training_id` in
  `meta`, and both participate in the envelope digest. Training the same data
  with the same parameters and seed again now creates a new model file and
  database row instead of overwriting the previous one. The database
  `created_at` uses the same timestamp.
* **The evaluation table is ordered newest first.** Models are sorted by
  `created_at` descending before rendering, matching the backend order instead
  of ranking them by verify balanced accuracy. The comparison is a raw ISO
  string comparison: `localeCompare` is locale-sensitive and misordered
  timestamps that differ only by their microsecond suffix. The footer reports
  the server's total model count when only the newest page is loaded.
* **Row-order retraining uses the complete fixed history.** When the scored
  test split has no date column, every selected train/verify row is used for
  each block; earlier labeled test rows are still taken in row order. This
  removes the truncation that left early blocks with too little history and
  made rolling retraining score far below direct training.

## Finance feature library

### Added

* **28 built-in finance steps.** A new `finance` catalogue category groups them
  into `price_action` (OHLC cleaning, upper/lower shadow, close position,
  intraday return, gap, range), `trend` (single and multi-horizon returns,
  moving-average distance, Bollinger position, MACD, drawdown, N-day range
  position, consecutive up/down streak), `volatility` (rolling volatility, ATR,
  RSI, return z-score), `volume` (volume ratio, turnover ratio, average trade
  size, VWAP deviation, volume z-score, Amihud illiquidity) and `sentiment`
  (news-score z-score, log news count). Every step has typed column/window/output
  parameters and rejects an existing output column instead of overwriting it.
* **Cross-day feature pack.** `finance_multi_return` writes 1/5/20-day returns
  from one step, `finance_range_position` measures the close inside the rolling
  high-low range, and `finance_streak` records the signed run of consecutive
  up/down days. The recipe also uses 5/20-day volatility and volume ratios and
  1/5-day lags of the news-score z-score.
* **`mark_ignored` role step.** A column can stay in the split tables and the
  hand-off while being removed from model features. The finance recipe uses it
  for `date`, so training never sees the calendar value but rolling retraining
  can still find the timeline. The recipe's raw-column `drop` uses the new
  `ignore_missing` flag, so a dataset without a `split` column can still run it.
* **Subcategory-aware step picker.** Catalogue categories may declare
  `subcategories`, and each step may declare its own `subcategory`; the console
  renders a second filter row inside the category and includes the subcategory in
  search.
* **`finance_daily` recipe.** The ready chain forward-fills and cleans the
  volume/price columns, adds the feature set, drops raw price/volume/turnover and
  `split` columns, marks `date` ignored, splits by time, then winsorizes and
  robust-scales the features using training-split statistics only. Recipes may
  now carry steps after the split; `finance_daily` uses that for the leak-free
  clipping and scaling tail.

All rolling finance features use the current row and earlier rows only; the
console and API therefore keep the same no-look-ahead contract as the existing
date and window flows.

## Rolling retraining during inference

### Added

* **Inference-time rolling retraining.** `infer` accepts
  `retrain_every_days`, `retrain_include_train` and `retrain_include_verify`.
  With `table=test` and an interval greater than zero it groups the test split
  by calendar days, refits each selected model with its saved algorithm and
  parameters on the chosen train/verify history plus earlier labeled test rows,
  and predicts only the current block. The block itself never enters its own
  training set. A windowed `date` column is found as `date_0 … date_{n-1}` and
  the last position (the current row) is used. A block without usable history
  falls back to the committed model, the saved model files are never rewritten,
  and the result payload reports `retrain` (`every_days`, both split flags,
  `date_column`, `blocks`). Without a date column, blocks are consecutive test
  rows, N rows per block, and `date_column` is empty; the console reports the
  fallback as row order.
* **推理页滚动重训控件.** A switch, an interval input and one checkbox for the
  train split and one for the verify split sit next to **开始推理**. The result
  alert repeats the interval, block count and date column. The training page no
  longer exposes rolling retraining.
* **Live inference progress.** The inference run logs model loading, the scored
  input, each model, every retraining block and the final vote to the job NDJSON
  and the event stream, so the console's live log shows the same progress while
  the request is still running.

## Richer inference results

### Added

* **Whole-file inference summaries.** `GET /v1/workspaces/:name/inferences/:hash`
  now returns a `summary` computed from the complete result CSV: the
  `prediction_column`, ordered `predictions` label/count pairs,
  `feature_columns`, `label_count`, and — when the input carries the current
  hand-off label — `label_column`, `labeled_rows` and quality metrics
  (accuracy, balanced accuracy, macro precision/recall/F1, weighted F1, MCC,
  Kappa and the confusion matrix). The existing `rows` page is unchanged, so a
  caller can show statistics for the whole run without fetching every row.

### Changed

* **结果展示 selects one run and shows only inference detail.** Rows that share
  a result hash are merged into one run; a searchable dropdown selects the run
  and the panel below shows its row/column/class/model statistics, the
  whole-file prediction distribution, accuracy/balanced accuracy and the
  related macro metrics with a confusion matrix when ground truth is present,
  per-model weights, the voting strategy, result/input hashes and file status,
  output columns, and a server-paged result preview. Preprocessing, evaluation
  and search data stay off this page.

## Preprocessing AI, searchable step picker and final-structure preview

### Added

* **AI 配置 on the preprocessing page.** It sends the same desensitised project
  snapshot as training and search, plus the available built-in and pandas step
  catalogue and the current chain shape (steps and their order, no parameter
  values). Columns with at most 20 distinct sampled values now carry that value
  set, so the model can map a value-based split (`train`/`valid`/`test`) instead
  of guessing; `by=column` is accepted only when the plan covers every known
  value and targets both train and verify. Wider columns still send only counts
  and aggregates. The answer is a complete preprocessing plan
  (`source`, `label`, `steps`) using only `builtin` / `pandas` flows. Real
  column names and the label column name are sent so a step can name the exact
  columns it needs; dataset tokens are resolved back to real file names in the
  browser, parameters are validated against the catalog, and the plan must
  contain exactly one split with any sliding window before it. The plan replaces
  only the `preprocess` settings key; custom Python source is never requested or
  sent.
* **Search inside the built-in step picker.** A search field filters all
  built-in and pandas flows by title, name, summary or category, so a step can be
  found without walking the category sidebar first.

### Changed

* **AI snapshots retain real column and label names.** File names, absolute
  paths, raw rows and cell values remain hidden, but column names are no longer
  replaced by `field_n` tokens. This lets the model return concrete column
  references for preprocessing steps and keeps training/search prompts
  consistent.
* **预览结构 shows only the completed final structure.** The raw upload section
  was removed. The button stays disabled until preprocessing has produced a
  hand-off and is disabled again as soon as the chain, source or label changes;
  the modal then reads the hand-off tables and lists their rows, column counts
  and column kinds.

### Fixed

* **LLM prompt rules now match the validator and snapshot.** The training
  prompt no longer tells the model to write defaults it cannot know; the search
  prompt states the `seed` constraint; the preprocessing prompt names the
  selected source's label/columns, allows the current source fallback, and only
  promises numeric ranges when a hand-off exists.
* **Finite preprocessing lists now render and validate their options.**
  `date_calendar.parts`, `dt_parts.parts` and the rolling `functions`
  parameters declare their allowed values; `ParamSpec` validates every list
  item, the console renders them as multi-selects, and the AI config parser
  rejects values outside the list. The step description now says `dayofweek`
  instead of the misleading `weekday`, and legacy `weekday` input is accepted
  as an alias for `dayofweek`. `date_cyclic.periods` still accepts custom
  numeric periods but now suggests the named periods (`weekday`, `day`, `month`,
  `year`, `hour`) instead of unrelated column names.
* **Preprocessing AI split and step-shape handling.** A plan with
  `train=0.8, verify=0.2` and no `test` share is now accepted as a two-way
  split instead of being turned into an invalid 1.15 total; a `test:true` flag
  with no room is reported instead of silently dropped. The parser also accepts
  the host's native step shapes (`{"type":"builtin","name":"sort"}` and
  `{"type":"pandas","op":"query"}`), bare step arrays, and `null` split shares.
* **The selected data file is always in the AI snapshot.** When `data/` has
  more than three files, the file currently chosen on the preprocessing page is
  added to the probe set, and its full column-name list is sent separately
  (`current_columns`, capped at 500 names with a total count). This keeps the
  AI from suggesting columns for the wrong file.
* **AI 配置 no longer fails with “（空响应）”.** Some reasoning providers stream
  the whole answer as `reasoning_content` and leave `content` empty; the SDK now
  falls back to that text when no real content arrived. If the final answer is
  still empty, the console retries once with an output budget of at least 8192
  tokens, and a persistent empty response now explains what to change. The
  preprocessing step catalogue sent to the model was also made compact (short
  summaries and type/choice/bound parameter maps) so large flows fit smaller
  context windows.

## Bayesian search, saved-model inference and results-only console

### Added

* **`bayesian` hyper-parameter search** alongside the existing strategies.
  It is a Tree-structured Parzen Estimator in the same unit cube: the best
  quarter of scored trials models the good density `l(x)`, the remainder models
  the bad density `g(x)`, both as Gaussian KDEs, and the next point is the
  candidate with the highest `l(x)/g(x)` from a random pool plus local
  perturbations around good trials. Until four trials have a score it samples
  uniformly. The strategy is deterministic for a given seed and has no
  strategy-specific options.
* **Weighted multi-model inference from a table.** The console's inference page
  is an auto-increment table: each row selects a model and a non-negative
  weight, rows can be added and removed, and the run sends the table as
  `weighted_average` voting. Result rows expose the resolved `weights` object.
* **Deleting unsaved models.** `DELETE /v1/workspaces/:name/models/:hash`
  removes an uncommitted model together with its evaluation sidecar and returns
  the deleted files and the remaining count. The evaluation page shows a delete
  action for these rows; a committed model keeps the action disabled until it is
  withdrawn. The SDK exposes this as `models.remove()` with
  `DeleteModelResult`.

### Changed

* **Inference only accepts committed models.** An uncommitted hash in
  `model_hashes` is now a 400, even when it is named explicitly; omitting the
  list still means "all committed models".
* **The results page is results-only.** It now renders a single inference
  result card with the result table and row preview. Workspace stage, datasets,
  models and their metrics, search trials, splits and hand-off views were
  removed from that page.

## Training and search correctness fixes

### Fixed

* Scale-sensitive scikit-learn algorithms no longer hide a `StandardScaler`
  inside the fitted estimator. Standardisation is an explicit preprocessing
  step: add the built-in `scale` flow with `method=standard` after the split.
  It learns center/spread on train, applies them to verify/test, and the state
  travels in the model's preprocessing plan so inference replays the same
  transform. Columns such as turnover and returns can differ in magnitude by
  more than 10^12; leaving them unscaled makes the logistic optimiser diverge
  into NaN coefficients, which showed up as balanced accuracy stuck at exactly
  0.5.
* A scikit-learn search trial whose optimiser produces non-finite coefficients
  is now a failed trial with an actionable message instead of a persisted model.
* `penalty="none"` on logistic regression is passed through as `None`; omitting
  the key had silently selected scikit-learn's default L2 penalty.
* The console's search-space editor now builds numeric ranges the same way the
  server does: centred on the declared default and clamped by the safety bounds,
  instead of offering `tol` 0…1 or `max_iter` 1…100000.

## AI-assisted page configuration

### Added

* **训练** and **搜索** pages have a page-level **AI 配置** action. It collects a
  desensitised workspace snapshot (stage/counts, split sizes, column kinds and
  magnitudes, class counts, model metrics, past trials, inference counts and the
  current page configuration), sends it with the algorithm catalogue to the
  browser-configured LLM, validates the returned complete configuration against
  the declared algorithms, types, bounds and choices, and directly replaces that
  page's settings. Training only writes `train`; search only writes `search`;
  other pages' settings are untouched. Invalid entries are reported but never
  applied.
* Desensitisation removes the workspace name, description, absolute paths,
  uploaded file names, column names, label vocabulary, custom Python source and
  every raw cell value before the request. Datasets and columns are replaced by
  `dataset_n` / `field_n` tokens; only rounded numeric aggregates, class counts,
  parameter tables and metrics leave the browser. The reverse token map stays in
  the browser.
* The configuration prompts now spell out a strict JSON example (double-quoted
  keys, unquoted numbers, `algorithms` as an array). Parsing tolerates fenced
  JSON, surrounding prose, trailing commas, a `config` wrapper and numeric
  strings before validation.

## LLM provider selection, interruption and live output

### Added

* The **设置** dialog offers built-in OpenAI-compatible platforms (OpenAI,
  DeepSeek, Moonshot, Zhipu, SiliconFlow, DashScope, OpenRouter, Groq, Together,
  Ollama, LM Studio) and a custom base URL. After the URL and key are entered the
  console calls the provider's `/models` endpoint and renders the model name as a
  dropdown; manual entry appears only when that query fails.
* The SDK exports `listModels` and `modelsEndpoint` for the model query.
* The explainability page has **停止分析**, which aborts the in-flight request
  and keeps the page reusable. AI configuration has the same stop control.
* Raw model deltas are mirrored into the live console log while they stream,
  instead of only reporting a character count.
* A discrete search parameter with declared choices (including booleans) can be
  switched on and reduced to a subset; only the selected values are sent.

## Reasoning effort and robust LLM decoding

### Added

* The LLM settings dialog has a **思维强度** selector with `auto`, `none`,
  `minimal`, `low`, `medium`, `high` and `xhigh`. Non-auto levels are sent as
  `reasoning_effort`; `auto` omits the field. The default output limit is now
  4096 because reasoning tokens count towards it.
* `LlmConfig.reasoningEffort` is part of the SDK contract.

### Fixed

* The chat reader now detects SSE `data:` events from the body instead of
  trusting `content-type`, accepts newline-delimited chat JSON, array content
  blocks and non-streaming JSON. Previously a provider that streamed SSE with a
  wrong/missing content type returned the raw `data:` transcript, which then
  always failed as "大模型返回的 JSON 无法解析".
* Config extraction now tries fenced blocks, the whole body, every balanced
  `{...}` span and double-encoded JSON strings. Temporary objects in reasoning
  text no longer hide the real answer; preferred keys (`algorithms`, `strategy`,
  `trials`) select the actual config.

## Workspace copy

### Added

* `workspace action=copy` (aliases `duplicate` / `clone`) requires
  `target=<new name>` and clones the whole workspace directory: data,
  preprocessing state, hand-off database, models, evaluations, inference
  records, scripts, logs and `meta/settings.json`. The copied metadata gets the
  new name and a fresh timestamp; the source is untouched. Copying onto itself,
  onto an existing workspace, with a running source job or with symbolic links
  in the source is a conflict.
* The workspaces page has a **复制** action with a target-name/description
  dialog, and the SDK exposes `client.workspaces.copy({name, target})`.

## Per-flow task controls, model withdrawal and bound recipes

### Changed

* The global task panel at the bottom of the console is gone. Preprocess,
  training, hyper-parameter search and inference each show a stop button next to
  their start button while their own job is running.
* A model now stores the preprocessing recipe it was trained with in its model
  envelope. Inference replays that model's plan on raw input instead of the
  workspace's current hand-off recipe; models sharing a plan share one replay.
  Table inference rejects a model whose recipe no longer matches the current
  hand-off, and models with different plans cannot vote together unless the
  strategy is `single`.
* The explainability page no longer renders project data before the answer
  arrives. Data blocks appear only inside the completed LLM sections, together
  with the analysis that references them.

### Added

* `commit --mode uncommit --model_hashes …` withdraws committed models. The
  evaluation page exposes **撤回所选**, and inference now uses only committed
  models.

## Explainability page and browser-side LLM

### Added

* A new **可解释性** step after **结果展示**. It collects a compact project
  snapshot (workspace stage, splits, model metrics, search trials and inference
  records), asks an LLM for structured sections, and renders every section's
  analysis next to the data blocks that section references. Section titles and
  referenced blocks are chosen by the model; malformed output falls back to the
  raw answer with all blocks attached.
* The header **设置** dialog configures the LLM (base URL, API key, model,
  temperature, max output tokens). The document lives in browser
  `localStorage`; the Python host neither receives nor stores it.
* `fakedream-sdk` gained `chatCompletion` / `chatCompletionsEndpoint` / `LlmError`
  for OpenAI-compatible streaming providers. `simple-web` continues to reach the
  network only through the SDK.
* LLM connection, streaming and completion phases are written to the live
  console, and the partial answer is rendered while the stream is running.

## Workspace settings and stoppable tasks

### Added

* A workspace's preprocessing recipe, training algorithms and search plan are
  saved through the existing `settings` command. The console restores them when
  the workspace is reopened instead of asking for them again.
* `POST /v1/workspaces/:name/jobs/:job_id/cancel` requests a cooperative stop.
  Preprocessing terminates its worker process; training and searches stop at the
  next fitted model or trial boundary; inference stops between models and rows.
  A stopped job is recorded as `cancelled`, and each running flow page exposes
  a stop control next to its start button.

## Preprocessing — single-stage flow chain

### Changed

* Preprocessing is one chain of Python/pandas flows followed by exactly one
  split flow. The old `action=split` / `action=transform` stages and their
  `staged.sqlite` / `split.json` hand-off are gone; the split flow now produces
  train, verify and (optionally) test in the same run.
* Built-in flows, pandas operations and user scripts share the same categorised
  catalogue. A script still receives `run(ctx, df)` with pandas/numpy injected.
* The sliding-window flow moved into the chain, before the split. It takes `n`,
  uses the pipeline label, turns every `n` consecutive rows into one row of
  `<column>_i` values and keeps the label column plain.
* Every run re-reads the uploaded source and atomically replaces the previous
  hand-off. Stale split artefacts are removed instead of being reused.

## FakePurity — Python-only fork

Derived from `twilight/FakeDreamV2` (tag `baseline-fakedream-v2`) with the web
training and inference path removed.

### Removed

* `browser/` — the WebAssembly + TF.js + WebGPU host, its worker RPC, IDBFS and
  GPU kernels, and its conformance tests.
* `backend/` — the C++ HTTP engine that also served as the wasm core, including
  `apps/wasm_main.cpp` and the GPU bridge.
* `libs/mamba`, `libs/xlstm` — the C++ sequence-model libraries the backend linked.
* The root CMake build (`CMakeLists.txt`, `CMakePresets.json`, `cmake/`,
  `third_party/dependencies.json`, `fetch_deps.py`, `build.ps1`, `verify.ps1`).
* `contract/gpu-limits.json`, `contract/weight-map.json`, the `fdw`/`tfjs` payload
  kinds and the cross-host compatibility tooling.
* The `--host`/`--worker-url` flags, `WorkerTransport` and `HostKind` in the SDK.
* The console's Web backend: `webHost.ts`, the preprocessing Worker, the wasm
  dev-server plugin and the `fakedream-browser` dependency.
* The C++ library, backend, wasm and migration pages of the documentation site.

### Fixed

* A dataset name containing a NUL byte (or any control character) answered with a
  500; `safe_filename` now rejects it with `kInvalidArgument`.
* `PUT`, `PATCH`, `TRACE` and `CONNECT` fell through to `http.server`'s HTML 501
  page; every method now answers with the JSON envelope (405 on a known route).
  `HEAD` on a GET route returns the GET headers without a body.
* A random split that mixed ratios and row counts (`0.5/0.5/0.5`) was truncated
  into row counts and produced a 18/1/1 split; fractional row counts are now
  rejected. The two unit systems are documented.
* `hyper-search` accepted a non-numeric `space.min` (500), a non-positive `step`
  (a negative step looped forever in `grid`), `log` sampling from zero, unknown
  dimension keys and choices the parameter cannot accept; all are now
  `kInvalidArgument` with the offending key named.
* `meta/settings.json` and the split state file were written in place; both are
  now written through a temporary file and renamed, so a crash cannot leave a
  half-written document.
* Self-regressive inference filled the oldest history slot of the first rows with
  the first prediction instead of the documented vocabulary placeholder, so the
  first `window-2` rows saw a history that never happened. The window features
  are also built once instead of once per row (was O(n²)).
* Every atomic write used one fixed temporary name (`.tmp-handoff.sqlite`), so two
  concurrent jobs on the same workspace wrote the same scratch file and one of
  them failed with `kInternal` (SQLite "table already exists" / "readonly
  database"). Each write now uses `.tmp-<name>.<pid>-<token>`; four concurrent
  preprocess requests all succeed.
* On Windows the atomic rename itself failed with `PermissionError: [WinError 5]`
  while any reader still held the destination open — one concurrent preprocess
  plus a hand-off view was enough to answer 500. Renames now retry a sharing
  violation for up to three seconds before failing.
* Blank lines in a CSV were parsed as rows: a trailing newline added an all-null
  row (which could reach training), and a leading blank line became an empty
  header that made every row "malformed". Blank lines are skipped and a file with
  no header row is `kPreprocessFailed`.
* `delimiter` set to `"`, CR, LF or NUL reached `csv.reader` and answered 500; it
  is now `kInvalidArgument`. A field larger than the parser's 128 KiB limit and a
  non-UTF-8 dataset also answered 500; both are `kPreprocessFailed` with a
  readable detail.
* An uploaded name longer than the platform path allowed failed inside the write
  with a raw `FileNotFoundError` (500); names are now checked before the write
  (255 bytes per component, `MAX_PATH` minus the temporary suffix) and a name
  ending in a dot is rejected instead of being silently rewritten by Windows.
* An inline Lua step could not be given a display name: `source` and `source_name`
  together were rejected even though the documentation calls `source_name` a
  display name. The two are now independent, and `script` remains mutually
  exclusive with `source`.
* A Lua step's `ctx.state` was the live worker table, so the state recorded in the
  hand-off as "the training state" had already been mutated by verify and test.
  Each split now returns a snapshot; the recorded state is the one train produced.
* `weights` accepted `nan` and `inf`: a `nan` weight silently discarded that
  model's vote and an `inf` weight always won. Both are `kInvalidArgument`.
* `commit mode=filter` with a mistyped metric (`test.accuraci > 0.8`) answered
  "no model matches", which reads like a legitimate empty result; the metric name
  is now validated and the error lists the accepted names.
* A JSON `null` for an option was coerced to the string `"None"` (`delimiter`) or
  rejected (`window`, `seed`, `bootstrap`); `null` now means "not provided".
* A corrupt `meta/workspace.json` made `GET /v1/workspaces` and every context call
  fail with 500, and `workspace create if_exists=true` could not repair it. The
  file is treated as absent and rebuilt on the next access; `has_metadata` reports
  whether a readable document exists.
* A corrupt `meta/settings.json` answered 500; `settings action=get` now returns
  the same empty document as "never saved" and `action=set` replaces it.
* A corrupt `meta/fakedream.db` escaped as `kInternal` with a raw
  `sqlite3.DatabaseError`; it is now `kDatabaseError`. A corrupt
  `preprocessed/split.json` now says "run preprocess with action=split again"
  instead of surfacing `JSONDecodeError` or blaming the step list.
* Rejecting an oversized body left the unread body on a keep-alive connection, so
  the next request line was parsed from it and answered with `http.server`'s HTML
  501. The rejection now closes the connection. A client that announced a body and
  stopped sending one pinned a worker thread forever; sockets now have a 60 s
  timeout and a timed-out request is closed without a response.
* `hyper-search` validated `gamma_min` against `gamma` and `radius_min` against
  `radius_max` only when both keys were supplied. A lone `gamma_min` above the
  default field (or a lone `radius_min` above the default maximum) reached the
  strategy, where the floor/range then moved the wrong way. Both pairs are now
  compared against their merged defaults and rejected with `kInvalidArgument`.
* A CSV cell past the first 200 values used for kind inference could disagree with
  the inferred kind and escape as a raw `ValueError` (500). Such a value is now a
  `kPreprocessFailed` that names the column and the offending cell.

### Changed

* `contract/capabilities.schema.json` and `model-envelope.schema.json` accept the
  `python` host only; devices are `cpu` and `cuda`.
* `read_envelope` validates a single host marker and no longer takes `reader` or
  `allow_foreign`.
* `errors.json` is pinned to the `ErrorCode` enum by a contract test instead of
  being exported from the C++ dump tool.
* Live conformance runs against the Python host only, over the same fixtures.

## 2.1.0 — quantum-inspired annealing

Adds a sixth hyper-parameter search strategy, `quantum-annealing`, to the Python
host and to the C++ backend that also serves the browser host.  The contract, the
SDK constant list, the debug web client and the documentation move with it.

### Added

* **`quantum-annealing`.** A single-chain annealer whose proposal kernel is a
  superposition of the thermal Gaussian step and a mirror jump about the best
  accepted point.  The mixing weight is the ground-state population of a two-level
  system in a transverse field, `p = 0.5 * (1 - T / sqrt(T*T + gamma*gamma))`, and
  the field decays on its own schedule faster than the temperature.
* **Options `gamma`, `gamma_min` and `tunneling`** (`0.6`, `1e-6`, `0.85`).  They
  are validated at the entry point: a negative field, a floor above the field or a
  decay outside `(0, 1]` is a `kInvalidArgument`, not a failure halfway through the
  budget.
* `tunneling_probability()` in `backend/include/fakedream/backend/search.hpp` and
  the matching helper in `python/fakedream/search/strategies.py`, so both hosts pin
  the same reference values in their own tests.

### Changed

* The repository version is 2.1.0 (root and backend CMake, `version_parts()`, the
  model envelope, Python, SDK, browser host, docs site and the contract fixtures).
* `hyper-search` documentation and `contract/commands.json` list the new strategy
  and its options.

### Notes

* The strategy is **classical**: the field only shapes the proposal.  There is no
  quantum simulation and no speed-up claim.  With `gamma = 0` the mixing weight is
  exactly zero, no extra random number is drawn, and the trial sequence is
  identical to `annealing`; the test suite compares the two runs trial by trial.

## 2.0.0 — one client, two hosts, one contract

FakeDream 2.0 splits the product into a single TypeScript entry point, a Python
host and a browser host, both speaking the same contract.  The model file format,
the script language and the SDK constructor changed; models and scripts from 1.x
do not carry over.

### Breaking changes

* **SDK construction.** `createClient({ host: 'python' | 'browser' })` is the
  documented constructor and `host` is mandatory.  `createFakeDreamClient` still
  exists for 1.x callers and defaults to the Python host; a browser caller must
  pass a Worker-like `worker` and the new `WorkerTransport` is used under the
  hood.
* **Host selection in the CLI.** `--host python|browser` selects the host
  (default `python`); `--base-url` only applies to the Python host and
  `--worker-url` only to the browser host.
* **Preprocessing is Lua-only.** A step of type `"python"` is rejected with the
  message that names the replacement; there is no Python sandbox.  The 20
  built-in steps and the `fd.*` helpers live once in `contract/lua/` and are
  loaded by both hosts.
* **Model format.** Models are `fakedream-model/2` envelopes.  A 1.x model file
  is not readable, and the payload table now separates `torch`, `sklearn`,
  `lgbm_text`, `xgb_json`, `fdw` and `tfjs`; only `lgbm_text` and `xgb_json` can
  cross hosts, and only with matching library versions.
* **Device semantics.** `gpu=on` is a demand, not a hint: an algorithm without a
  GPU path fails with `kDeviceUnavailable` instead of running on the CPU.
  Responses carry `device_used`.
* **Error table.** Error codes, HTTP statuses, exit codes and retryability are
  declared in `contract/errors.json`; the SDK maps the same table, so a numeric
  code no longer depends on which host answered.
* **Test policy.** The generated differential corpora (1,237,536 lines) and their
  generators are gone.  Tests are handwritten; the repository-wide gate is
  `scripts/test_quality.py`.

### Added

* `contract/`: command catalogue, error table, capability document, model
  envelope, FD-Tab, GPU limits, weight map, Lua prelude and the 20 built-in
  steps, plus handwritten fixtures.
* `browser/`: the browser host — wasm loader, Worker RPC, capability parsing,
  device selection, IDBFS persistence, Lua sandbox guards, TF.js lazy loading and
  the ten WebGPU kernels with CPU references.
* `backend/src/gpu_backend.cpp`: a synchronous GPU bridge with an explicit CPU
  fallback and a device-loss path.
* `wasm32-debug` and `wasm32-release` presets, `cmake/toolchains/emscripten.cmake`,
  and the `fdx_core_*` ABI used by the browser host.
* `python/`: `lupa`-embedded LuaJIT 2.1 worker, capability metadata, and model
  envelope v2.
* `scripts/test_quality.py`, `mutation_probe.py`, `privacy_scan.py`,
  `hygiene.py`; `scripts/verify.ps1` now drives every package gate.

### Changed

* The C++ HTTP server is one host implementation behind the SDK; the browser host
  exposes the same routes through `fdx_core_handle`.
* `libs/mamba` and `libs/xlstm` keep their own version (0.1.0) and their own test
  gates; the repository version is 2.0.0.
* `docs/` documents the architecture and the Lua runtime as they are implemented,
  including the Python host's worker process.

### Removed

* `tests/generated/`, `tests/matrix/` and the five test-data generators.
* The Python preprocessing sandbox from the step contract (`type: "python"`).
* The v1 single-format model envelope reader.

### Verified

| package | line coverage | notes |
|---|---|---|
| `libs/mamba` | 100% (3,906/3,906) | scalar and SIMD backends compared |
| `libs/xlstm` | 100% (2,053/2,053) | gradients checked against finite differences |
| `backend/` | 100% (13,976/13,976) | native and Emscripten builds |
| `python/` | 100% (6,448/6,448) | Lua worker included |
| `browser/` | 100% statements, lines, functions | real wasm conformance in Node |
| `sdk/` | 100% statements, lines, functions | LoopbackPort browser-host e2e |

The 2.0x test/source ratio is met by `browser/` and `sdk/`; `backend/` and
`python/` run at 0.98x and 1.16x, an accepted exception recorded in
`docs/quality.md`.  All other quality gates are enforced.

## 1.0.0 — monorepo consolidation

Five directories that lived side by side were merged into this single
repository.  No production code was rewritten: every package behaves exactly as
before, and each one keeps its own coverage and test-ratio gate.

### Added

* Root build tree: one `CMakeLists.txt` and one `CMakePresets.json` configure and
  build `libs/mamba` and `libs/xlstm` together, with a single `ctest` entry point.
* `cmake/Dependencies.cmake`: the only place where third-party C++ code is
  declared (Eigen 3.4.0, doctest 2.4.11, both pinned by SHA256), unpacked into a
  single `<build>/_deps` directory and reused by both libraries.
* `third_party/cache/`: local archive cache so a configure never has to download
  the same archive twice; `FD_DEPS_OFFLINE=ON` (the preset default) turns a
  missing archive into an error instead of a silent download.
* `scripts/msvc-env.ps1`: reconstructs the MSVC + Windows SDK environment from
  the on-disk layout, so builds work where `vcvars64.bat` cannot read the
  registry.
* `scripts/build.ps1`, `scripts/verify.ps1`: one command to build, test and check
  every gate.
* Root `README.md`, `AGENTS.md`, `.gitignore`, `.gitattributes`, and
  `docs/migration/` (baseline numbers and the post-migration report).

### Changed

* `python/` — the workbench package moved from the repository root into its own
  directory.  Its entry points, HTTP contract (`python/api.md`) and test commands
  are unchanged.
* `libs/mamba/cmake/FetchDoctest.cmake` — reuses the shared `doctest::doctest`
  target when the monorepo provides it, and keeps the flat `"doctest.h"` include
  the test suite has always used.
* `libs/xlstm/cmake/deps.cmake` — adopts the Eigen source directory provided by
  the root dependencies module instead of unpacking a second copy.

### Removed

* The empty `fakedream-wasm` directory (no files, no history).
* Per-project virtual environments and build trees (`libs/*/build`,
  `libs/mamba/.venv`, `libs/xlstm/.emsdk`), all reproducible from the pinned
  dependencies; the repository now has exactly one `.venv` at its root.

### Verified

| package | line coverage | test/source ratio | command |
|---|---|---|---|
| `libs/mamba` | 100% (3905/3905) | 30.03x | `ctest`, `scripts/coverage.py`, `scripts/test_stats.py` |
| `libs/xlstm` | 100% (2053/2053) | 31.99x | `ctest`, `scripts/coverage.py`, `scripts/test_ratio.py` |
| `python/` | 100% | 31.63x | `coverage run -m pytest`, `scripts/check_test_ratio.py` |
| `sdk/` | 100% | 32.56x | `npm run verify` |
