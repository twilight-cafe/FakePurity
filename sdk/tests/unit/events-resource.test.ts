import { describe, expect, it } from 'vitest';
import { EventsResource } from '../../src/resources/events';
import { HttpTransport } from '../../src/http/transport';
import {
  FakeDreamApiError,
  FakeDreamProtocolError,
} from '../../src/errors';
import type { FakeDreamEvent } from '../../src/types/events';
import { FetchMock, jsonError } from '../support/fetch-mock';
import { controlledResponse, ndjsonResponse } from '../support/stream';

function eventsWith(mock: FetchMock): EventsResource {
  return new EventsResource(new HttpTransport({ fetch: mock.fetch }));
}

async function settle(): Promise<void> {
  await new Promise((resolve) => setTimeout(resolve, 0));
  await new Promise((resolve) => setTimeout(resolve, 0));
}

describe('EventsResource.subscribe', () => {
  it('delivers every event and closes once at the end of the stream', async () => {
    const mock = new FetchMock().enqueue(
      ndjsonResponse([
        '{"event":"ready","protocol":"ndjson/1"}\n',
        '{"event":"progress","stage":"train","current":1,"total":3}\n',
        '{"event":"heartbeat"}\n',
      ]),
    );
    const events = eventsWith(mock);
    const received: FakeDreamEvent[] = [];
    let closes = 0;
    const subscription = events.subscribe({
      onEvent(event) {
        received.push(event);
      },
      onClose() {
        closes += 1;
      },
    });
    await subscription.done;
    expect(received).toHaveLength(3);
    expect(received[0]).toEqual({ event: 'ready', protocol: 'ndjson/1' });
    expect(received[1]).toEqual({
      event: 'progress',
      stage: 'train',
      current: 1,
      total: 3,
    });
    expect(received[2]).toEqual({ event: 'heartbeat' });
    expect(closes).toBe(1);
    expect(subscription.closed).toBe(true);
    expect(mock.last.url).toBe('http://127.0.0.1:8899/v1/events');
    expect(mock.last.headers.accept).toBe('application/x-ndjson');
  });

  it('passes custom headers to the event request', async () => {
    const mock = new FetchMock().enqueue(ndjsonResponse([]));
    const events = eventsWith(mock);
    const subscription = events.subscribe({ headers: { 'X-Trace': 'abc' } });
    await subscription.done;
    expect(mock.last.headers['x-trace']).toBe('abc');
  });

  it('closes idempotently and never delivers events after close', async () => {
    const controlled = controlledResponse();
    const mock = new FetchMock().enqueue(controlled.response);
    const events = eventsWith(mock);
    const received: FakeDreamEvent[] = [];
    let closes = 0;
    const subscription = events.subscribe({
      onEvent(event) {
        received.push(event);
      },
      onClose() {
        closes += 1;
      },
    });
    subscription.close();
    subscription.close();
    controlled.push('{"event":"heartbeat"}\n');
    controlled.close();
    await subscription.done;
    await settle();
    expect(subscription.closed).toBe(true);
    expect(closes).toBe(1);
    expect(received).toEqual([]);
  });

  it('closes immediately for an already aborted signal without fetching', async () => {
    const mock = new FetchMock();
    const events = eventsWith(mock);
    const controller = new AbortController();
    const reason = new Error('already');
    controller.abort(reason);
    let closes = 0;
    let errors = 0;
    const subscription = events.subscribe({
      signal: controller.signal,
      onError() {
        errors += 1;
      },
      onClose() {
        closes += 1;
      },
    });
    expect(subscription.closed).toBe(true);
    expect(closes).toBe(1);
    expect(mock.count).toBe(0);
    await subscription.done;
    expect(errors).toBe(0);
  });

  it('closes silently when the external signal aborts during the stream', async () => {
    const controlled = controlledResponse();
    const mock = new FetchMock().enqueue(controlled.response);
    const events = eventsWith(mock);
    const controller = new AbortController();
    let closes = 0;
    let errors = 0;
    const subscription = events.subscribe({
      signal: controller.signal,
      onError() {
        errors += 1;
      },
      onClose() {
        closes += 1;
      },
    });
    controller.abort(new Error('stop'));
    await subscription.done;
    controlled.close();
    await settle();
    expect(subscription.closed).toBe(true);
    expect(closes).toBe(1);
    expect(errors).toBe(0);
  });

  it('reports a server API error once and closes', async () => {
    const mock = new FetchMock().enqueue(
      jsonError({ code: 'kNotImplemented', number: 2005, message: 'disabled' }, 501),
    );
    const events = eventsWith(mock);
    const errors: unknown[] = [];
    let closes = 0;
    const subscription = events.subscribe({
      onError(error) {
        errors.push(error);
      },
      onClose() {
        closes += 1;
      },
    });
    await subscription.done;
    expect(errors).toHaveLength(1);
    expect(errors[0]).toBeInstanceOf(FakeDreamApiError);
    expect(closes).toBe(1);
    expect(subscription.closed).toBe(true);
  });

  it('reports malformed NDJSON once and closes', async () => {
    const mock = new FetchMock().enqueue(ndjsonResponse(['{oops\n']));
    const events = eventsWith(mock);
    const errors: unknown[] = [];
    const subscription = events.subscribe({
      onError(error) {
        errors.push(error);
      },
    });
    await subscription.done;
    expect(errors).toHaveLength(1);
    expect(errors[0]).toBeInstanceOf(FakeDreamProtocolError);
  });

  it('turns an onEvent exception into one onError call', async () => {
    const mock = new FetchMock().enqueue(ndjsonResponse(['{"event":"heartbeat"}\n']));
    const events = eventsWith(mock);
    const errors: unknown[] = [];
    let closes = 0;
    const subscription = events.subscribe({
      onEvent() {
        throw new Error('consumer failed');
      },
      onError(error) {
        errors.push(error);
      },
      onClose() {
        closes += 1;
      },
    });
    await subscription.done;
    expect(errors).toHaveLength(1);
    expect((errors[0] as Error).message).toBe('consumer failed');
    expect(closes).toBe(1);
  });

  it('swallows an exception from onError', async () => {
    const mock = new FetchMock().enqueue(
      jsonError({ code: 'kInternal', number: 5000, message: 'boom' }, 500),
    );
    const events = eventsWith(mock);
    const subscription = events.subscribe({
      onError() {
        throw new Error('error handler failed');
      },
    });
    await expect(subscription.done).resolves.toBeUndefined();
    expect(subscription.closed).toBe(true);
  });

  it('swallows an exception from onClose', async () => {
    const mock = new FetchMock().enqueue(ndjsonResponse([]));
    const events = eventsWith(mock);
    const subscription = events.subscribe({
      onClose() {
        throw new Error('close handler failed');
      },
    });
    await expect(subscription.done).resolves.toBeUndefined();
    expect(subscription.closed).toBe(true);
  });

  it('works without any callbacks', async () => {
    const mock = new FetchMock().enqueue(ndjsonResponse(['{"event":"heartbeat"}\n']));
    const events = eventsWith(mock);
    const subscription = events.subscribe();
    await subscription.done;
    expect(subscription.closed).toBe(true);
  });

  it('does not close twice when the signal aborts after a natural end', async () => {
    const mock = new FetchMock().enqueue(ndjsonResponse([]));
    const events = eventsWith(mock);
    const controller = new AbortController();
    let closes = 0;
    const subscription = events.subscribe({
      signal: controller.signal,
      onClose() {
        closes += 1;
      },
    });
    await subscription.done;
    controller.abort();
    expect(closes).toBe(1);
  });

  it('delivers an unknown event as an unknown event object', async () => {
    const mock = new FetchMock().enqueue(
      ndjsonResponse(['{"event":"custom","value":1}\n']),
    );
    const events = eventsWith(mock);
    const received: FakeDreamEvent[] = [];
    const subscription = events.subscribe({
      onEvent(event) {
        received.push(event);
      },
    });
    await subscription.done;
    expect(received).toEqual([
      { event: 'unknown', name: 'custom', raw: { event: 'custom', value: 1 } },
    ]);
  });
});

describe('EventsResource.iterate', () => {
  it('yields every event until the stream closes', async () => {
    const mock = new FetchMock().enqueue(
      ndjsonResponse([
        '{"event":"ready","protocol":"ndjson/1"}\n',
        '{"event":"heartbeat"}\n',
      ]),
    );
    const events = eventsWith(mock);
    const received: FakeDreamEvent[] = [];
    for await (const event of events.iterate()) received.push(event);
    expect(received).toHaveLength(2);
    expect(received[0]?.event).toBe('ready');
    expect(received[1]?.event).toBe('heartbeat');
  });

  it('accepts custom headers', async () => {
    const mock = new FetchMock().enqueue(ndjsonResponse([]));
    const events = eventsWith(mock);
    for await (const _event of events.iterate({ headers: { 'X-A': 'b' } })) {
      // no events
    }
    expect(mock.last.headers['x-a']).toBe('b');
  });

  it('stops cleanly when the consumer breaks', async () => {
    const controlled = controlledResponse();
    controlled.push('{"event":"heartbeat"}\n');
    const mock = new FetchMock().enqueue(controlled.response);
    const events = eventsWith(mock);
    const iterator = events.iterate();
    const first = await iterator.next();
    expect(first.value).toEqual({ event: 'heartbeat' });
    await iterator.return(undefined);
    await settle();
  });

  it('rejects an already aborted signal before fetching', async () => {
    const mock = new FetchMock();
    const events = eventsWith(mock);
    const controller = new AbortController();
    const reason = new Error('already');
    controller.abort(reason);
    await expect(events.iterate({ signal: controller.signal }).next()).rejects.toBe(
      reason,
    );
    expect(mock.count).toBe(0);
  });

  it('rejects when the signal aborts while reading', async () => {
    const controlled = controlledResponse();
    const mock = new FetchMock().enqueue(controlled.response);
    const events = eventsWith(mock);
    const controller = new AbortController();
    const reason = new Error('stop reading');
    const iterator = events.iterate({ signal: controller.signal });
    const next = iterator.next();
    controller.abort(reason);
    controlled.fail(reason);
    await expect(next).rejects.toBe(reason);
  });

  it('propagates a server API error', async () => {
    const mock = new FetchMock().enqueue(
      jsonError({ code: 'kResourceLimitExceeded', number: 3000, message: 'busy' }, 429),
    );
    const events = eventsWith(mock);
    await expect(events.iterate().next()).rejects.toBeInstanceOf(
      FakeDreamApiError,
    );
  });

  it('propagates a malformed NDJSON line', async () => {
    const mock = new FetchMock().enqueue(ndjsonResponse(['not-json\n']));
    const events = eventsWith(mock);
    await expect(events.iterate().next()).rejects.toBeInstanceOf(
      FakeDreamProtocolError,
    );
  });

  it('finishes normally when the controlled stream closes', async () => {
    const controlled = controlledResponse();
    const mock = new FetchMock().enqueue(controlled.response);
    const events = eventsWith(mock);
    const iterator = events.iterate();
    const next = iterator.next();
    controlled.push('{"event":"heartbeat"}\n');
    controlled.close();
    await expect(next).resolves.toEqual({
      value: { event: 'heartbeat' },
      done: false,
    });
    await expect(iterator.next()).resolves.toEqual({ value: undefined, done: true });
  });
});
