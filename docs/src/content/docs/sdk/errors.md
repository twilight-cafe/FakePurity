---
title: Errors and pagination
description: The five error classes, the stable code table, the helpers that map codes to HTTP status and exit codes, and the pagination rules the SDK enforces.
---

## Class hierarchy

```text
Error
└── FakeDreamError
    ├── FakeDreamApiError          server returned ok:false
    ├── FakeDreamNetworkError      fetch failed / connection lost
    ├── FakeDreamProtocolError     body is not the expected envelope
    ├── FakeDreamTimeoutError      the SDK's own timeout fired
    └── FakeDreamValidationError   the SDK rejected the call before sending
```

A user abort is **not** wrapped: it surfaces as the native `AbortError` with the
caller's reason, so `catch (e) { if (e.name === 'AbortError') … }` works as
expected.

## `FakeDreamApiError`

```ts
class FakeDreamApiError extends FakeDreamError {
  readonly code: string;        // "kNotFound"
  readonly number: number;      // 1001
  readonly httpStatus: number;  // 404
  readonly detail?: string;
  readonly exitCode?: number;   // only on the command channel
  is(code: string): boolean;
}
```

Thrown when the server returns an envelope with `ok: false`. The fields are
copied verbatim, including `detail` (machine-relevant context such as the
offending value or the available alternatives).

```ts
try {
  await client.workspaces.get('absent');
} catch (error) {
  if (error instanceof FakeDreamApiError) {
    console.error(error.code, error.number, error.httpStatus, error.detail);
    if (error.is('kNotFound')) {
      // create it, or list what exists
    }
  }
}
```

Branch on `code` (or `number`); never parse `message`.

## The other four

| Class | Extra fields | Thrown when |
|---|---|---|
| `FakeDreamNetworkError` | `cause` | `fetch` rejected, connection dropped, stream could not be opened |
| `FakeDreamProtocolError` | `status?`, `body?`, `cause?` | body is empty or not JSON; no boolean `ok`; `ok:true` with a non-2xx status; missing `data`; malformed error payload; invalid NDJSON line |
| `FakeDreamTimeoutError` | `timeoutMs` | the linked timeout fired before the response completed |
| `FakeDreamValidationError` | `parameter?` | client-side rejection: bad `baseUrl`, `timeoutMs`, pagination, upload body/target/name, non-serialisable JSON |

```ts
import {
  FakeDreamApiError,
  FakeDreamNetworkError,
  FakeDreamProtocolError,
  FakeDreamTimeoutError,
  FakeDreamValidationError,
} from 'fakedream-sdk';
```

## Code table

`ERROR_CODES` is exported, and `ERROR_CODE_BY_NUMBER` maps the number back to the
name:

| `number` | `code` | HTTP | `exitCode` |
|---:|---|---:|---:|
| 1000 | `kInvalidArgument` | 400 | 2 |
| 1001 | `kNotFound` | 404 | 3 |
| 1002 | `kConflict` | 409 | 3 |
| 1003 | `kParseError` | 400 | 2 |
| 1004 | `kIoError` | 500 | 4 |
| 1005 | `kDatabaseError` | 500 | 4 |
| 2000 | `kAlgorithmUnavailable` | 500 | 5 |
| 2001 | `kTrainingFailed` | 500 | 5 |
| 2002 | `kCancelled` | 500 | 6 |
| 2003 | `kModelLoadFailed` | 500 | 5 |
| 2004 | `kInferenceFailed` | 500 | 5 |
| 2005 | `kNotImplemented` | 501 | 5 |
| 2006 | `kPreprocessFailed` | 500 | 5 |
| 3000 | `kResourceLimitExceeded` | 429 | 5 |
| 5000 | `kInternal` | 500 | 5 |

Helpers:

```ts
errorCodeName(1001);            // "kNotFound"  ("kUnknown" for an unknown number)
httpStatusForErrorCode(1001);   // 404
exitCodeForErrorCode(1001);     // 3
apiErrorFromPayload(payload, httpStatus, cause?);
```

`apiErrorFromPayload` is what the transport uses internally; it leaves
`exitCode` undefined because a plain route failure does not carry one.

## Pagination validation

Pagination is validated before the request:

- `offset`/`limit` and `page`/`pageSize` are mutually exclusive; mixing them
  throws `FakeDreamValidationError` with `parameter = 'pagination'`.
- Integers only: `offset >= 0`, `limit >= 1`, `page >= 1`, `pageSize >= 1`.
- The endpoint maximum is enforced (see [Resources](/sdk/resources/#pagination-limits-the-sdk-enforces)).
- `pageSize` is sent as `page_size`; booleans are sent as `1`/`0`.

```ts
await client.models.list('demo', { page: 2, pageSize: 50 });   // page/page_size
await client.models.list('demo', { offset: 50, limit: 50 });   // offset/limit
await client.models.list('demo', { page: 1, limit: 10 });      // throws
```

## Upload validation

| Check | Error parameter |
|---|---|
| `target` in `data`, `infer/data`, `meta/scripts` | `target` |
| `name` is a non-empty string | `name` |
| body is `Blob`, `ArrayBuffer`, view or string | `body` |
| body is non-empty | `body` |
| body ≤ 64 MiB | `body` |

These are all client-side: an invalid upload never reaches the server, so a
retry with corrected arguments is safe.

## Transport validation

| Check | Error parameter |
|---|---|
| `baseUrl` non-empty, http/https, no credentials, no query/hash | `baseUrl` |
| `fetch` available or injected | `fetch` |
| `timeoutMs` integer ≥ 0 | `timeoutMs` |
| path segment non-empty | `path` |
| JSON body serialisable | `json` |

## Reading a failure end to end

```ts
try {
  await client.commands.infer({ workspace: 'demo', table: 'test' });
} catch (error) {
  if (error instanceof FakeDreamApiError) {
    // error.code    "kInferenceFailed"
    // error.number  2004
    // error.httpStatus 500
    // error.exitCode   5   (command channel)
    // error.detail     "missing columns: close, volume"
  } else if (error instanceof FakeDreamNetworkError) {
    // nothing was received: the server may be down or the port is wrong
  } else {
    throw error;
  }
}
```

`detail` is the field that makes a failure actionable; it is populated by both
backends for the failures a caller can fix (missing columns, bad expression,
unknown algorithm, unassigned split values).
