---
title: Resources
description: Every resource method of the TypeScript SDK, its parameters and the shape it resolves to.
---

The client groups the endpoints into ten resources. Methods resolve to the
`data` field of the envelope (the wrapper is stripped by the transport) and throw
a typed error for anything else.

Pagination is accepted as `offset`/`limit` **or** `page`/`pageSize`, never both;
the SDK validates the choice and the per-endpoint maximum before sending.

## `system`

| Method | Request | Resolves to |
|---|---|---|
| `health()` | `GET /v1/health` | `Health` — `status`, `version`, `build`, `pid`, `subscribers`, `data_root`, `workspaces`, `events` |
| `version()` | `GET /v1/version` | `VersionInfo` — `version`, `build`, `major`, `minor`, `patch` |
| `commands()` | `GET /v1/commands` | `CommandsDocument` — `count`, `commands[]`, `aliases{}`, `text` |
| `help(command?)` | `GET /v1/help?command=…` | `HelpDocument` — `text` |

## `workspaces`

| Method | Request | Resolves to |
|---|---|---|
| `list()` | `GET /v1/workspaces` | `WorkspacesList` — `data_root`, `default_workspace`, `count`, `workspaces[]` |
| `create(input)` | `POST /v1/workspaces` | `WorkspaceContext` |
| `copy(input)` | `POST /v1/command` (`workspace action=copy`) | `WorkspaceContext` |
| `get(name)` | alias of `context` | `WorkspaceContext` |
| `context(name)` | `GET /v1/workspaces/:name` | `WorkspaceContext` |
| `inventory(name)` | `GET /v1/workspaces/:name/inventory` | `WorkspaceInventory` |
| `files(name, options?)` | `GET /v1/workspaces/:name/files?target=` | `WorkspaceFiles` — one fixed directory's file list; defaults to `data` |
| `remove(name, options?)` | `DELETE /v1/workspaces/:name?force=` | `RemoveWorkspaceResult` |
| `upload(name, input)` | `POST /v1/workspaces/:name/files` | `UploadResult` |
| `removeFile(name, options)` | `DELETE /v1/workspaces/:name/files` | `RemoveFileResult` |

```ts
await client.workspaces.create({ name: 'demo', description: 'first run', ifExists: false });
await client.workspaces.copy({ name: 'demo', target: 'demo-copy' });
```

`create` maps `ifExists` to the wire field `if_exists`. `remove` takes
`{ force?: boolean }`; deleting a non-empty workspace without it is a 409.

### Upload

```ts
interface UploadInput {
  target: 'data' | 'infer/data' | 'meta/scripts';
  name: string;
  body: Blob | ArrayBuffer | ArrayBufferView | string;
  overwrite?: boolean;
}
```

- The body is sent as raw bytes, not multipart.
- Empty bodies and bodies over **64 MiB** are rejected client-side with
  `FakeDreamValidationError` (`body`, `target`, `name` identify the parameter).
- `overwrite` is sent as `1`/`0`; without it, a same-name file in `data/` is 409.
- `infer/data` is content-addressed; uploading identical bytes twice returns
  `created: false`.

```ts
const uploaded = await client.workspaces.upload('demo', {
  target: 'data',
  name: 'prices.csv',
  body: new Uint8Array(buffer),
  overwrite: true,
});
console.log(uploaded.sha256, uploaded.bytes);

// one dataset, `target` defaults to data
const removed = await client.workspaces.removeFile('demo', { name: 'prices.csv' });
console.log(removed.removed, removed.bytes);
```

## `models`

| Method | Request | Resolves to |
|---|---|---|
| `list(workspace, options?)` | `GET …/models` | `ModelsPage` |
| `evaluation(workspace, hash, options?)` | `GET …/models/:hash/evaluation` | `EvaluationPage` |
| `remove(workspace, hash)` | `DELETE …/models/:hash` | `DeleteModelResult` |

`ModelListOptions`: `committed?`, `isBest?`, `algorithm?` plus pagination
(default 100, max 500). `committed` and `isBest` are sent as `1`/`0`.

`EvaluationOptions`: `split?: 'train' | 'verify' | 'test'` plus pagination
(default 50, max 5000).

```ts
const page = await client.models.list('demo', { committed: true, limit: 50 });
const evalPage = await client.models.evaluation('demo', page.models[0].hash, {
  split: 'test',
  pageSize: 500,
});
```

`ModelsPage` fields: `workspace`, `has_database`, `count`, `committed_count`,
`matched`, `offset`, `limit`, `models[]`. A model row carries `hash`, `library`,
`algorithm`, `applied_job`, `trained_job`, `is_best`, `committed`,
`committed_at`, `created_at`, `search_job`, `params`, `params_json`, `metrics`,
`metrics_json`, `labels`, `file{name,exists,bytes}`.

`remove` deletes an uncommitted model and its evaluation sidecar. It resolves to
`DeleteModelResult` — `workspace`, `deleted`, `files[]`, `count` — and a
committed model is a 409 until it is withdrawn.

```ts
const removed = await client.models.remove('demo', page.models[0].hash);
console.log(removed.files, removed.count);
```

## `jobs`

| Method | Request | Resolves to |
|---|---|---|
| `list(workspace, options?)` | `GET …/jobs?status=` | `JobsPage` |
| `cancel(workspace, jobId)` | `POST …/jobs/:jobId/cancel` | `JobCancelResult` |

`JobListOptions`: `status?: 'running' | 'succeeded' | 'failed' | 'cancelled'`
plus pagination (default 100, max 500).

A `JobRow` carries `job_id`, `operation`, `action`, `status`, `started_at`,
`finished_at`, `state_hash`, `error_code`, `error_message`, `log_path`, `params`,
`result` and their JSON string forms. A running row may also carry
`stop_requested`; `cancel` resolves to `JobCancelResult` with the workspace, the
job id, `stop_requested: true` and the current `job` row.

## `inferences`

| Method | Request | Resolves to |
|---|---|---|
| `list(workspace, options?)` | `GET …/inferences` | `InferencesPage` |
| `rows(workspace, resultHash, options?)` | `GET …/inferences/:hash` | `InferenceResultPage` |

Limits: `inferences` default 100 / max 500; `inferenceRows` default 50 / max
5000.

```ts
const runs = await client.inferences.list('demo');
const rows = await client.inferences.rows('demo', runs.inferences[0].result_hash, {
  limit: 200,
});
```

`InferenceResultPage.rows` is `Array<Record<string, string>>` — values stay text
on purpose, so a caller decides how to parse them. Its `summary` covers the
whole result file, not just the requested page: `prediction_column`,
`predictions` (label/count pairs), `feature_columns`, `label_count`, plus
`label_column`, `labeled_rows` and `metrics` when the input carries the
hand-off label. `metrics` contains accuracy, balanced accuracy, macro
precision/recall/F1, weighted F1, MCC, Kappa and the confusion matrix.

## `data`

| Method | Request | Resolves to |
|---|---|---|
| `handoff(workspace, options?)` | `GET …/handoff?table=` | `HandoffPage` |
| `dataset(workspace, { name, rows? })` | `GET …/dataset?name=&rows=` | `DatasetProbe` |
| `history(options)` | `GET /v1/history?workspace=` | `HistoryPage` |

- `handoff`: `table?: 'train' | 'verify' | 'test'`, pagination default 200 / max
  5000. `has_handoff` is `false` before preprocessing.
- `dataset`: `name` is required; `rows` defaults to 200 and must be 1…2000.
- `history`: `workspace` is required; `startDate`/`endDate` become `start_date`/
  `end_date`. Pagination is fixed at 100/100.

```ts
await client.data.handoff('demo', { table: 'test', limit: 200 });
await client.data.dataset('demo', { name: 'prices.csv', rows: 100 });
await client.data.history({ workspace: 'demo', startDate: '2026-01-01', page: 1, pageSize: 50 });
```

## `scripts`

| Method | Request | Resolves to |
|---|---|---|
| `list(workspace)` | `GET …/scripts` | `ScriptsPage` — `workspace`, `count`, `scripts[{name,bytes,sha256}]` |

This resource is read-only: scripts are uploaded through
`workspaces.upload({ target: 'meta/scripts' })`.

## `search`

| Method | Request | Resolves to |
|---|---|---|
| `trials(workspace, options?)` | `GET …/search?job_id=` | `SearchTrialsPage` |

`SearchTrialsOptions`: `jobId?` plus pagination (default 500, max 5000). Each
trial carries `trial`, `strategy`, `score`, `params`, `status`, `error`,
`model_hash`, `duration_ms`.

## `commands`

See [Command channel](/sdk/commands/). Summary:

```ts
client.commands.run(name, args, options?)
client.commands.version / config / configSet / diagnose / doctor
client.commands.workspace / preprocess / train / hyperSearch / commit / infer
```

Every helper resolves to the command's `data` **plus** `CommandMetadata`
(`job_id?`, `stage?`, `duration_ms?`, `log_path?`, `text?`, `warnings?`).

## `events`

See [Events](/sdk/events/).

```ts
const subscription = client.events.subscribe({ onEvent, onError, onClose });
for await (const event of client.events.iterate({ signal })) { … }
```

## Pagination limits the SDK enforces

| Endpoint | Default | Maximum |
|---|---:|---:|
| `models`, `jobs`, `inferences` | 100 | 500 |
| `evaluation` | 50 | 5000 |
| `inferenceRows` | 50 | 5000 |
| `handoff` | 200 | 5000 |
| `history` | 100 | 100 |
| `search` | 500 | 5000 |

Requesting a `limit` or `pageSize` above the maximum throws
`FakeDreamValidationError` before the request is sent, instead of relying on the
server to reject it. `offset >= 0`, `limit >= 1`, `page >= 1` and
`pageSize >= 1` are enforced the same way.
