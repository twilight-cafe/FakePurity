---
title: Web console
description: The React console in simple-web/ — how to run it, what each screen covers, and how its Playwright suite drives it.
---

`simple-web/` is the thin console over the Python host. It is a private Vite
application (React 18, TypeScript, antd) that talks to a running host through
`fakedream-sdk` only; it never calls `fetch` itself and knows nothing about the
host's internals.

## Running it

```bash
# both processes, then a browser
python launch.py

# or, by hand
cd python && python -m fakedream --port 8899        # terminal 1 — the host
cd simple-web && npm ci && npm run dev              # terminal 2 — the console
```

The console has no connection form. It reads the host address from
`?backend=`, connects on load, and goes straight to the first step of the flow:

```text
http://127.0.0.1:5173/?backend=http://127.0.0.1:8899
```

The address is remembered in `localStorage`, so a reload or a bookmark stays on
the same host; without a parameter and without a remembered value it falls back
to `http://127.0.0.1:8899`. Starting the host is not the page's job, so a failed
health check offers a retry and nothing else. `launch.py` writes its real port
into the parameter for you.

## Screens

| Route | Purpose |
|---|---|
| `/` | Opens the first flow step of the workspace that is there (`default` first) |
| `/workspaces` | List, create, copy, rename and delete workspaces |
| `/workspaces/:name/data` | Upload CSV/TSV/JSON/JSONL/Parquet, inspect the table, drop columns |
| `/workspaces/:name/preprocess` | Pick the uploaded file and label, build one flow chain (built-in flows, pandas operations, a user Python script, the sliding window and the split flow), search the built-in picker, then run it; **AI 配置** replaces the whole preprocessing plan. The final structure is previewable only after a run has produced the hand-off |
| `/workspaces/:name/train` | Pick algorithms and parameters; run training; **AI 配置** replaces the whole training plan |
| `/workspaces/:name/search` | Hyper-parameter search over the trained algorithms, with an independent trials budget per algorithm; **AI 配置** replaces the whole search plan |
| `/workspaces/:name/evaluate` | Compare metrics with the newest models first, commit or withdraw models, and delete models that were never committed |
| `/workspaces/:name/infer` | An auto-increment table of **committed** models with per-model weights; optionally enable **滚动重训** (interval in days and whether each refit uses the train/verify split); run weighted voting and inspect the result |
| `/workspaces/:name/results` | Only inference results — the result table and a row preview, with no workspace stage, dataset, model or search sections |
| `/workspaces/:name/explain` | Explainability: the project summary goes to a browser-configured LLM, which decides the sections; each section is rendered together with the data blocks it references |

Every page reads and writes through the SDK, so the same request shapes are used
by any other client. The log panel subscribes to `/v1/events` and renders NDJSON
lines as they arrive; the explainability page also streams its LLM phases into
the same console. Each running flow owns its stop button next to the start
button: preprocess, train, hyper-search and infer cancel their own job instead
of sharing a global task panel. The preprocessing recipe, training algorithm
list and search plan are stored in the workspace's server-side settings, so they
survive closing and reopening the workspace.

In **评估**, the table is sorted by training time, newest first, so the latest
run is always at the top. Selecting a committed model enables **撤回所选**; the
model returns to the uncommitted state and is no longer picked up by inference.
The table lists every model, including search trials and training runs that were
never committed;
the row action deletes those unsaved models (with a confirmation) while a
committed model's delete button stays disabled until it is withdrawn. Deleting
removes the model file and its per-row evaluation.

In **推理**, the table starts with every committed model and each row has a model
selector and a non-negative weight. **添加模型** appends a row and the remove
action drops one; the run sends the table as `weighted_average` voting. Models
that are not committed never appear in the selector, and the page is the only
place that builds this wire request. **滚动重训** adds a switch, an interval in
days (or rows when the test split has no date column) and one checkbox for the
train split and one for the verify split; the result alert repeats the interval,
block count and date column or says that blocks follow row order. Inference streams
its stages and per-block progress into the live log below the page: model
loading, the scored input, each model and retraining block, and the final vote.
**结果展示** is intentionally results-only but shows what the inference
produced: the top selector picks one result file,
and the panel below renders its statistics, the prediction distribution over
the whole file (not just the preview), accuracy/balanced accuracy and related
metrics with a confusion matrix when the input carries the label, each
model's weight, the voting strategy, result/input hashes and file status, the
output columns, and a server-paged preview of the result rows. **可解释性** starts with only the
explanation button — no project data is shown until the model has answered,
then every LLM section is rendered together with the data blocks it
references.

Each workspace card also has **复制**: enter a new name (and optionally a new
description) and the server clones the entire workspace — uploaded data,
preprocessing state, the hand-off database, models, evaluations, inference
records, scripts, logs and settings — into a new directory. The source is
untouched; an existing target name, the same name, or a source with a running
job is a conflict.

The **预处理**, **训练** and **搜索** pages each have a page-level **AI 配置**
button. It collects a desensitised snapshot of the workspace — stage and counts,
split sizes, real column names, kinds and magnitudes, small distinct value sets,
class counts, model metrics, previous search trials, inference counts and the
current page configuration — and sends
it with the relevant catalogue to the configured LLM. The answer is a complete
configuration for that page: the preprocessing file, label and built-in/pandas
step chain; the training algorithm list with parameters; or the search strategy,
budget, metric and per-algorithm spaces. It is validated against the declared
steps, algorithms, types, bounds and choices, then **directly replaces that
page's settings**. A page never writes another page's settings key: preprocessing
replaces `preprocess`, training replaces `train`, and search replaces `search`.
The preprocessing prompt returns only built-in and pandas steps, never custom
Python source; invalid entries are reported but not applied. The step catalogue
sent to the model is compacted (short summaries plus parameter types, choices
and bounds). For preprocessing, the currently selected data file is always
included even when `data/` has many files, and its column names are sent
separately (`current_columns`, capped at 500 with a total count) so the model
can name the exact columns each step needs. If a reasoning provider returns only `reasoning_content` or an
empty stream, the SDK reads the reasoning text and the console retries once with
a larger output budget; a persistent empty answer is reported with an
actionable message instead of an empty JSON error.

The preprocessing step picker has a search field that filters every built-in and
pandas flow by name, title, summary, category or subcategory. Categories may
declare subcategories — the finance category uses `price_action`, `trend`,
`volatility`, `volume` and `sentiment` — and entering such a category shows a
second folder level with those subcategories; scripts appear after entering a
subcategory, with a back action to the subcategory list. Parameters with a finite list of values —
calendar `parts` and rolling `functions`, for example — are rendered as
multi-selects and are validated against that list; the mixed `periods` parameter
still accepts custom numeric periods while suggesting the named ones.
**预览结构** is disabled while the current chain has not been run (or has been
edited since the last run); once the hand-off exists it shows only the final
output tables and their column structure, not the raw upload.

Desensitisation happens before the request: the workspace name, description,
absolute paths, uploaded file names and custom Python source are removed. Real
column names and the label column name stay readable so the model can return
concrete column references for preprocessing scripts and parameters; datasets
are replaced by stable `dataset_1` tokens. A column whose sampled values contain
at most 20 distinct strings carries that value set, which lets the model map
`by=column` splits such as `train`/`valid`/`test` without guessing. Wider
columns contribute only counts and numeric aggregates. The model never receives
raw rows or label-cell values, and the dataset token map never leaves the
browser.

The header's **设置** button opens the console settings. It offers built-in
OpenAI-compatible platforms (OpenAI, DeepSeek, Moonshot, Zhipu, SiliconFlow,
DashScope, OpenRouter, Groq, Together, Ollama, LM Studio) plus **自定义** for any
other base URL. After the base URL and key are entered, the console queries
`<baseUrl>/models` and shows the model name as a dropdown. Manual model entry is
only offered when that query is unavailable or fails. The temperature, output
limit and **思维强度** (`auto` / `none` / `minimal` / `low` / `medium` / `high` /
`xhigh`) are edited as before. `auto` omits `reasoning_effort`; the other levels
send it to OpenAI-compatible reasoning models. Reasoning tokens count towards
the output limit, so the dialog recommends at least 4096. The document is kept
in this browser's `localStorage` and is never sent to the Python host; only the
desensitised snapshot is sent to the configured LLM endpoint when the user
starts an explanation or an AI configuration. The explainability page has
**停止分析**, which aborts the in-flight request, and raw model output is mirrored
into the live console log as it streams.

In the search-space editor, a parameter with declared choices (including
booleans) can be switched on and then reduced to a subset; only the selected
values are sent in the search space.

## Tests

The suite is Playwright, driven the way a person uses the console: every step is a
click or a keystroke, never a direct HTTP call.

```bash
cd simple-web
npx playwright install chrome
npm run test:e2e
```

`tests/e2e/global-setup.ts` starts the Python host on port 8901 with a fresh data
root under `simple-web/.e2e-data/`, waits for `/v1/health`, and tears it down
afterwards. Type checking and the production build are separate:

```bash
npm run typecheck
npm run build
```
