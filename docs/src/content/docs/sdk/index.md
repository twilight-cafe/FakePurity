---
title: TypeScript SDK
description: fakedream-sdk — install, create a client, configure transport, and run the full pipeline from TypeScript.
---

`sdk/` is `fakedream-sdk`, a zero-runtime-dependency TypeScript client for the
FakeDream HTTP API. It uses standard `fetch`, `AbortSignal`, `ReadableStream` and
`TextDecoder`, runs in browsers and Node 18+, and ships ESM, CJS and `.d.ts`
builds.

It mirrors the wire contract in `contract/commands.json`, so the typed resources
and the command channel stay in step with the host: a command that exists in the
catalogue exists here, with the options the host validates.

## Install

```bash
npm install fakedream-sdk
```

```json
{
  "name": "fakedream-sdk",
  "version": "1.0.0",
  "type": "module",
  "main": "./dist/index.cjs",
  "module": "./dist/index.js",
  "types": "./dist/index.d.ts",
  "engines": { "node": ">=18" }
}
```

## Quick start

```ts
import { createFakeDreamClient } from 'fakedream-sdk';

const client = createFakeDreamClient({
  baseUrl: 'http://127.0.0.1:8899',
  headers: { 'X-Client': 'web' },
});

const health = await client.system.health();
console.log(health.version, health.data_root);

await client.workspaces.create({ name: 'demo', description: 'first run' });

await client.workspaces.upload('demo', {
  target: 'data',
  name: 'prices.csv',
  body: file,
});

await client.commands.preprocess({
  workspace: 'demo',
  source: 'prices.csv',
  label: 'next_day_up',
  split: {
    by: 'column',
    column: 'part',
    assign: { train: 'train', verify: 'verify', test: 'test' },
  },
  steps: [{ type: 'sort', params: { by: ['date'] } }],
});

await client.commands.train({
  workspace: 'demo',
  library: 'lightgbm',
  algorithm: 'gbdt',
});

await client.commands.commit({ workspace: 'demo', mode: 'best' });

const result = await client.commands.infer({
  workspace: 'demo',
  table: 'test',
  voting_strategy: 'majority',
});

console.log(result.result_hash, result.row_count);
```

## Client options

```ts
interface FakeDreamClientOptions {
  baseUrl?: string;                  // default http://127.0.0.1:8899
  fetch?: typeof fetch;              // inject a proxy, a test double, an interceptor
  headers?: Record<string, string>;  // sent with every request, mergeable per call
  credentials?: RequestCredentials;  // 'omit' | 'same-origin' | 'include'
  timeoutMs?: number;                // default 0 = no timeout
}
```

`FakeDreamClient` exposes the resources as readonly properties:

```ts
client.system;      client.workspaces;  client.models;
client.jobs;        client.inferences;  client.data;
client.scripts;     client.search;      client.commands;
client.events;
```

`createFakeDreamClient(options)` is a thin factory; `new FakeDreamClient(options)`
is equivalent.

## LLM client

The explainability page and the page-level **AI 配置** dialogs talk to a
browser-configured, OpenAI-compatible provider. That client lives in the SDK as
well, so `simple-web` still never calls `fetch` itself:

```ts
import { chatCompletion } from 'fakedream-sdk';

const answer = await chatCompletion(
  {
    baseUrl: 'http://127.0.0.1:11434/v1',
    model: 'llama3.1',
    temperature: 0.2,
    maxTokens: 2048,
  },
  [
    { role: 'system', content: 'Return one JSON object.' },
    { role: 'user', content: '...' },
  ],
  {
    callbacks: {
      onStatus: (message) => console.log(message),
      onText: (delta) => process.stdout.write(delta),
    },
  },
);
```

`chatCompletion` posts to `<baseUrl>/chat/completions` (`stream: true`), consumes
server-sent events and resolves to the assembled answer. If a reasoning provider
only streams `reasoning_content` / `reasoning` and leaves the final `content`
empty, the reader falls back to that text. The reader recognises
`data:` events even when the server labels the body `application/json`, accepts
newline-delimited chat objects, non-streaming JSON and array content blocks. The
request can carry `reasoningEffort` (`auto` / `none` / `minimal` / `low` /
`medium` / `high` / `xhigh`); `auto` omits the field, the rest are sent as
`reasoning_effort`. `chatCompletionsEndpoint` normalises a base URL or a full
endpoint. Failures throw `LlmError` with `status` (`0` for a transport failure)
and `detail`. This configuration is supplied by the caller and never reaches the
FakeDream host.

`listModels({baseUrl, apiKey})` queries `<baseUrl>/models` (accepting a full
`/chat/completions` URL as input) and returns `{id, owned_by?}[]`;
`modelsEndpoint` normalises the URL. Providers that do not expose the endpoint
reject with `LlmError`, which the console turns into manual model entry.

### `baseUrl` normalisation

| Input | Result |
|---|---|
| `http://127.0.0.1:8899/` | trailing slash removed |
| `https://host/api/` | subtree kept: `https://host/api` |
| `/api/` | same-origin relative path, kept as `/api` |
| `127.0.0.1:8899` | `http://` prepended |
| `ftp://host` | rejected (`FakeDreamValidationError`) |
| `//host` | rejected (protocol-relative) |
| `http://user:pass@host` | rejected (credentials in URL) |
| `host?x=1` / `host#x` | rejected (query or hash) |

An empty or non-string value is rejected before any request is made.

### Timeouts and cancellation

`timeoutMs` is an integer ≥ 0; `0` means no timeout, which is the right default
for training calls. Every request accepts an override:

```ts
const controller = new AbortController();
await client.commands.train(
  { workspace: 'demo', library: 'sklearn', algorithm: 'logistic_regression' },
  { signal: controller.signal, timeoutMs: 0 },
);
```

- A timeout throws `FakeDreamTimeoutError` with the configured `timeoutMs`.
- A user abort throws the native `AbortError` (with the caller's reason); it is
  not wrapped.
- The SDK does not retry and does not reconnect the event stream.

### Headers and body

- Client headers are merged with per-request headers; `Accept` defaults to
  `application/json` (`application/x-ndjson` for the stream).
- JSON bodies are serialised once; a non-serialisable value throws
  `FakeDreamValidationError` instead of sending `"undefined"`.
- Uploads send the raw bytes with `Content-Type: application/octet-stream`.

## What is exported

```ts
// client
FakeDreamClient, createFakeDreamClient

// errors
FakeDreamError, FakeDreamApiError, FakeDreamNetworkError,
FakeDreamProtocolError, FakeDreamTimeoutError, FakeDreamValidationError,
apiErrorFromPayload, errorCodeName, httpStatusForErrorCode, exitCodeForErrorCode

// constants
DEFAULT_BASE_URL, MAX_UPLOAD_BYTES, PACKAGE_VERSION,
ERROR_CODES, ERROR_CODE_BY_NUMBER, PAGE_LIMITS,
SPLITS, JOB_STATUSES, VOTING_STRATEGIES, SEARCH_STRATEGIES,
LIBRARIES, DEVICES, UPLOAD_TARGETS

// transport, for custom clients
HttpTransport, normalizeBaseUrl, joinUrl, encodePathSegment,
buildQuery, resolvePagination, parseEnvelope, parseJsonResponse,
parseEventLine, readNdjson

// every type in types/*
```

## Development

```bash
cd sdk
npm run typecheck       # tsc --noEmit
npm run test:coverage   # vitest + v8 coverage, 100% lines/statements/functions
npm run check:ratio     # tests/ ≥ 30 × src/ physical lines
npm run build           # ESM + CJS + declarations
npm run verify          # all of the above, in order
```

The fixtures under `tests/support/fixtures/` are generated by
`scripts/generate-fixtures.mjs` and contain real API shapes (220 models, 180
jobs, 120 inferences, 240 hand-off rows), so pagination and filtering tests run
against realistic data rather than three hand-written rows.

## Next

- [Resources](/sdk/resources/) — every method and its return type.
- [Command channel](/sdk/commands/) — typed helpers per command.
- [Events](/sdk/events/) — callback and async-iterator consumption.
- [Errors and pagination](/sdk/errors/) — the five error classes and the limits.
