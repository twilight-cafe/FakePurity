---
title: Events
description: Consuming the NDJSON event stream with callbacks or an async iterator, the event union and the lifecycle guarantees.
---

`GET /v1/events` streams `application/x-ndjson`. The SDK exposes it twice: a
subscription with callbacks, and an async generator for `for await`.

```ts
const subscription = client.events.subscribe({
  onEvent(event) {
    if (event.event === 'progress') {
      console.log(event.stage, event.current, event.total);
    }
  },
  onError(error) {
    console.error(error);
  },
  onClose() {
    console.log('event stream closed');
  },
});

subscription.close();
```

```ts
const controller = new AbortController();
for await (const event of client.events.iterate({ signal: controller.signal })) {
  if (event.event === 'result') break;
}
```

## Event union

```ts
type FakeDreamEvent =
  | ReadyEvent | ProgressEvent | LogEvent | HeartbeatEvent | ResultEvent
  | UnknownEvent;
```

| `event` | Fields | Meaning |
|---|---|---|
| `ready` | `protocol: 'ndjson/1'` | first line of every subscription |
| `progress` | `stage`, `current`, `total`, `message?` | long-running work |
| `log` | `level`, `message`, `fields?`, `stage?`, `at?` | job log line |
| `heartbeat` | — | keep-alive after `server.heartbeat_seconds` of silence |
| `result` | `command`, `ok`, `exit_code`, `data?`, `error?` | command finished |
| `unknown` | `name`, `raw` | a line the SDK does not know; preserved verbatim |

The `unknown` case is deliberate: a server that adds an event type does not
break an older client. A consumer that only cares about `progress` can ignore
the rest; one that logs everything can switch on `event.event`.

## Subscription API

```ts
interface EventSubscribeOptions {
  signal?: AbortSignal;
  headers?: Record<string, string>;
  onEvent?: (event: FakeDreamEvent) => void;
  onError?: (error: unknown) => void;
  onClose?: () => void;
}

interface EventSubscription {
  readonly closed: boolean;
  readonly done: Promise<void>;
  close(): void;
}
```

- `subscribe` returns immediately; the connection is opened asynchronously.
- `close()` is idempotent. It aborts the underlying request, calls `onClose`
  once, resolves `done`, and never calls `onError`.
- An already-aborted `signal` closes the subscription before any request is made.
- `done` resolves when the stream ends for any reason (closed, server ended,
  error). It never rejects.

Callbacks are isolated: an exception thrown inside `onEvent`, `onError` or
`onClose` is swallowed so a consumer bug cannot break the stream's lifecycle.

## Iterator API

```ts
async *iterate(options?: { signal?: AbortSignal; headers?: Record<string, string> }):
  AsyncGenerator<FakeDreamEvent>
```

- The generator opens its own connection per iteration; closing it (via `break`
  or `return`) cancels the request.
- Aborting the external signal throws the native abort reason (`AbortError`) out
  of the loop, not a `FakeDreamError`.
- A malformed line throws `FakeDreamProtocolError` with the offending text in
  `body`.

## Lifecycle and failures

| Situation | Effect |
|---|---|
| stream opens | `ready`, then the server's replay of the last events, then live frames |
| server closes / network drops | one `onError`, then `onClose`, then `done` resolves |
| invalid NDJSON line | one `FakeDreamProtocolError` through `onError`, then close |
| `close()` or abort | `onClose`, no `onError` |
| subscriber cap reached (429) | the opening request fails with `FakeDreamApiError` (`kResourceLimitExceeded`) |

The SDK does **not** reconnect or retry. A reconnecting UI should call
`subscribe` again and use the replayed ring buffer (the server replays the last
`tool.log_ring_size` events, default 200) to fill the gap — with the caveat that
events are not guaranteed exactly-once across a reconnect.

## Typical patterns

### Progress bar for a command

```ts
const client = createFakeDreamClient({ timeoutMs: 0 });
const sub = client.events.subscribe({
  onEvent(event) {
    if (event.event === 'progress' && event.total > 0) {
      setProgress(event.current / event.total);
    }
  },
});

try {
  const result = await client.commands.preprocess({ workspace: 'demo', /* … */ });
  console.log(result.job_id);
} finally {
  sub.close();
}
```

Subscribe **before** sending the command: the stream replays recent events, but
starting the command first can still lose the earliest progress frames.

### Waiting for a specific result

```ts
for await (const event of client.events.iterate()) {
  if (event.event === 'result' && event.command === 'train') {
    console.log(event.ok, event.exit_code);
    break;
  }
}
```

### Filtering logs

```ts
client.events.subscribe({
  onEvent(event) {
    if (event.event === 'log' && event.level === 'error') {
      console.error(event.stage, event.message, event.fields);
    }
  },
});
```

The stream is shared by every subscriber; each one gets the same replay plus live
frames. It is not a per-job channel — filter by `stage`, `command` or `job_id`
inside the payload.
