import { afterEach, describe, expect, it, vi } from 'vitest';
import {
  HttpTransport,
  type FetchLike,
} from '../../src/http/transport';
import {
  FakeDreamApiError,
  FakeDreamNetworkError,
  FakeDreamProtocolError,
  FakeDreamTimeoutError,
  FakeDreamValidationError,
} from '../../src/errors';
import {
  FetchMock,
  jsonError,
  jsonOk,
  textResponse,
} from '../support/fetch-mock';
import { ndjsonResponse } from '../support/stream';

afterEach(() => {
  vi.useRealTimers();
  vi.unstubAllGlobals();
});

function abortAwareReply(): (record: {
  init: RequestInit;
}) => Promise<Response> {
  return (record) =>
    new Promise<Response>((_resolve, reject) => {
      const signal = record.init.signal as AbortSignal;
      signal.addEventListener('abort', () => reject(signal.reason), { once: true });
    });
}

describe('HttpTransport constructor', () => {
  it('uses the default loopback base URL', () => {
    const mock = new FetchMock();
    const http = new HttpTransport({ fetch: mock.fetch });
    expect(http.baseUrl).toBe('http://127.0.0.1:8899');
  });

  it('normalizes a custom base URL', () => {
    const mock = new FetchMock();
    const http = new HttpTransport({ baseUrl: 'localhost:9000/api/', fetch: mock.fetch });
    expect(http.baseUrl).toBe('http://localhost:9000/api');
  });

  it('falls back to the global fetch implementation', () => {
    const mock = new FetchMock();
    vi.stubGlobal('fetch', mock.fetch);
    const http = new HttpTransport();
    expect(http.baseUrl).toBe('http://127.0.0.1:8899');
  });

  it('binds an injected fetch to the global receiver', async () => {
    const receivers: unknown[] = [];
    function receiverSensitive(
      this: unknown,
      _input: RequestInfo | URL,
      _init?: RequestInit,
    ): Promise<Response> {
      receivers.push(this);
      return Promise.resolve(jsonOk({ status: 'ok' }));
    }
    const http = new HttpTransport({
      baseUrl: 'http://receiver.test',
      fetch: receiverSensitive,
    });
    await http.request('GET', '/v1/health');
    expect(receivers).toEqual([globalThis]);
  });

  it('binds the global fetch before it is stored', async () => {
    const receivers: unknown[] = [];
    const impl = function (
      this: unknown,
      _input: RequestInfo | URL,
      _init?: RequestInit,
    ): Promise<Response> {
      receivers.push(this);
      return Promise.resolve(jsonOk({ version: '9.9.9' }));
    };
    vi.stubGlobal('fetch', impl);
    const http = new HttpTransport({ baseUrl: 'http://window.test' });
    const body = await http.request<{ version: string }>('GET', '/v1/version');
    expect(body.version).toBe('9.9.9');
    expect(receivers).toEqual([globalThis]);
  });

  it('rejects when fetch is unavailable', () => {
    vi.stubGlobal('fetch', undefined);
    expect(() => new HttpTransport()).toThrow('fetch is not available');
  });

  it('rejects a negative timeout', () => {
    const mock = new FetchMock();
    expect(() => new HttpTransport({ timeoutMs: -1, fetch: mock.fetch })).toThrow(
      FakeDreamValidationError,
    );
  });

  it('rejects a fractional timeout', () => {
    const mock = new FetchMock();
    expect(() => new HttpTransport({ timeoutMs: 1.5, fetch: mock.fetch })).toThrow(
      'timeoutMs must be an integer >= 0',
    );
  });

  it('rejects an invalid base URL', () => {
    const mock = new FetchMock();
    expect(() => new HttpTransport({ baseUrl: '', fetch: mock.fetch })).toThrow(
      FakeDreamValidationError,
    );
  });
});

describe('HttpTransport.request', () => {
  it('sends a GET request with a query string', async () => {
    const mock = new FetchMock().enqueue(jsonOk({ value: 1 }));
    const http = new HttpTransport({ fetch: mock.fetch });
    const result = await http.request<{ value: number }>('GET', '/v1/health', {
      query: { limit: 10, committed: true },
    });
    expect(result).toEqual({ value: 1 });
    expect(mock.last.url).toBe('http://127.0.0.1:8899/v1/health?limit=10&committed=1');
    expect(mock.last.init.method).toBe('GET');
    expect(mock.last.headers.accept).toBe('application/json');
  });

  it('adds a missing leading slash to the path', async () => {
    const mock = new FetchMock().enqueue(jsonOk({}));
    const http = new HttpTransport({ fetch: mock.fetch });
    await http.request('GET', 'v1/version');
    expect(mock.last.url).toBe('http://127.0.0.1:8899/v1/version');
  });

  it('keeps a base sub-path in the request URL', async () => {
    const mock = new FetchMock().enqueue(jsonOk({}));
    const http = new HttpTransport({
      baseUrl: 'http://proxy.local/api',
      fetch: mock.fetch,
    });
    await http.request('GET', '/v1/health');
    expect(mock.last.url).toBe('http://proxy.local/api/v1/health');
  });

  it('merges configured and per-request headers case-insensitively', async () => {
    const mock = new FetchMock().enqueue(jsonOk({}));
    const http = new HttpTransport({
      fetch: mock.fetch,
      headers: { 'X-Base': 'base', 'X-Shared': 'old' },
    });
    await http.request('GET', '/v1/health', {
      headers: { 'x-shared': 'new', 'X-Call': 'call' },
    });
    expect(mock.last.headers['x-base']).toBe('base');
    expect(mock.last.headers['x-shared']).toBe('new');
    expect(mock.last.headers['x-call']).toBe('call');
  });

  it('does not replace an explicit Accept header', async () => {
    const mock = new FetchMock().enqueue(jsonOk({}));
    const http = new HttpTransport({ fetch: mock.fetch });
    await http.request('GET', '/v1/health', {
      headers: { Accept: 'application/vnd.test+json' },
    });
    expect(mock.last.headers.accept).toBe('application/vnd.test+json');
  });

  it('serializes a JSON body and sets the content type', async () => {
    const mock = new FetchMock().enqueue(jsonOk({}));
    const http = new HttpTransport({ fetch: mock.fetch });
    await http.request('POST', '/v1/command', {
      json: { name: 'version', args: { short: true } },
    });
    expect(mock.last.init.method).toBe('POST');
    expect(mock.last.headers['content-type']).toBe('application/json');
    expect(mock.last.body).toBe('{"name":"version","args":{"short":true}}');
  });

  it('does not replace a configured content type for JSON', async () => {
    const mock = new FetchMock().enqueue(jsonOk({}));
    const http = new HttpTransport({
      fetch: mock.fetch,
      headers: { 'Content-Type': 'application/vnd.test+json' },
    });
    await http.request('POST', '/v1/command', { json: { a: 1 } });
    expect(mock.last.headers['content-type']).toBe('application/vnd.test+json');
  });

  it('sends a raw body with a custom content type', async () => {
    const mock = new FetchMock().enqueue(jsonOk({}));
    const http = new HttpTransport({ fetch: mock.fetch });
    await http.request('POST', '/v1/workspaces/demo/files', {
      body: 'raw-bytes',
      contentType: 'application/octet-stream',
    });
    expect(mock.last.body).toBe('raw-bytes');
    expect(mock.last.headers['content-type']).toBe('application/octet-stream');
  });

  it('does not replace an existing content type for a raw body', async () => {
    const mock = new FetchMock().enqueue(jsonOk({}));
    const http = new HttpTransport({
      fetch: mock.fetch,
      headers: { 'content-type': 'text/csv' },
    });
    await http.request('POST', '/v1/workspaces/demo/files', {
      body: 'a,b',
      contentType: 'application/octet-stream',
    });
    expect(mock.last.headers['content-type']).toBe('text/csv');
  });

  it('sends configured credentials', async () => {
    const mock = new FetchMock().enqueue(jsonOk({}));
    const http = new HttpTransport({
      fetch: mock.fetch,
      credentials: 'include',
    });
    await http.request('GET', '/v1/health');
    expect(mock.last.init.credentials).toBe('include');
  });

  it('lets a request override credentials', async () => {
    const mock = new FetchMock().enqueue(jsonOk({}));
    const http = new HttpTransport({
      fetch: mock.fetch,
      credentials: 'include',
    });
    await http.request('GET', '/v1/health', { credentials: 'omit' });
    expect(mock.last.init.credentials).toBe('omit');
  });

  it('omits credentials when none are configured', async () => {
    const mock = new FetchMock().enqueue(jsonOk({}));
    const http = new HttpTransport({ fetch: mock.fetch });
    await http.request('GET', '/v1/health');
    expect(mock.last.init.credentials).toBeUndefined();
  });

  it('returns undefined for a HEAD request without parsing the body', async () => {
    const mock = new FetchMock().enqueue(textResponse('not json'));
    const http = new HttpTransport({ fetch: mock.fetch });
    const result = await http.request('HEAD', '/v1/events');
    expect(result).toBeUndefined();
    expect(mock.last.init.method).toBe('HEAD');
  });

  it('returns undefined for a 204 response', async () => {
    const mock = new FetchMock().enqueue(new Response(null, { status: 204 }));
    const http = new HttpTransport({ fetch: mock.fetch });
    expect(await http.request('DELETE', '/v1/workspaces/demo')).toBeUndefined();
  });

  it('propagates a valid API error', async () => {
    const mock = new FetchMock().enqueue(
      jsonError({ code: 'kNotFound', number: 1001, message: 'missing' }, 404, 3),
    );
    const http = new HttpTransport({ fetch: mock.fetch });
    const error = await http.request('GET', '/v1/health').catch((value: unknown) => value);
    expect(error).toBeInstanceOf(FakeDreamApiError);
    expect((error as FakeDreamApiError).httpStatus).toBe(404);
    expect((error as FakeDreamApiError).exitCode).toBe(3);
  });

  it('propagates a protocol error', async () => {
    const mock = new FetchMock().enqueue(textResponse('<html>oops</html>', 500));
    const http = new HttpTransport({ fetch: mock.fetch });
    await expect(http.request('GET', '/v1/health')).rejects.toBeInstanceOf(
      FakeDreamProtocolError,
    );
  });

  it('wraps a fetch rejection as a network error', async () => {
    const cause = new TypeError('connection refused');
    const mock = new FetchMock().enqueue(cause);
    const http = new HttpTransport({ fetch: mock.fetch });
    const error = await http.request('GET', '/v1/health').catch((value: unknown) => value);
    expect(error).toBeInstanceOf(FakeDreamNetworkError);
    expect((error as FakeDreamNetworkError).cause).toBe(cause);
  });

  it('wraps a response body failure as a network error', async () => {
    const response = {
      status: 200,
      ok: true,
      text: async () => {
        throw new TypeError('reset during body');
      },
    } as unknown as Response;
    const mock = new FetchMock().enqueue(response);
    const http = new HttpTransport({ fetch: mock.fetch });
    const error = await http.request('GET', '/v1/health').catch((value: unknown) => value);
    expect(error).toBeInstanceOf(FakeDreamNetworkError);
    expect((error as FakeDreamNetworkError).message).toBe('response could not be read');
    expect((error as FakeDreamNetworkError).cause).toBeInstanceOf(TypeError);
  });

  it('rejects a non-serialisable JSON body', async () => {
    const mock = new FetchMock();
    const http = new HttpTransport({ fetch: mock.fetch });
    const circular: Record<string, unknown> = {};
    circular.self = circular;
    await expect(
      http.request('POST', '/v1/command', { json: circular }),
    ).rejects.toThrow('request body is not JSON serialisable');
    expect(mock.count).toBe(0);
  });

  it('rejects a JSON body that stringify drops', async () => {
    const mock = new FetchMock();
    const http = new HttpTransport({ fetch: mock.fetch });
    await expect(
      http.request('POST', '/v1/command', { json: () => undefined }),
    ).rejects.toThrow('request body is not JSON serialisable');
  });

  it('rejects an invalid per-request timeout', async () => {
    const mock = new FetchMock();
    const http = new HttpTransport({ fetch: mock.fetch });
    await expect(
      http.request('GET', '/v1/health', { timeoutMs: -5 }),
    ).rejects.toThrow(FakeDreamValidationError);
  });

  it('times out a request using the per-request timeout', async () => {
    vi.useFakeTimers();
    const mock = new FetchMock().enqueue(abortAwareReply() as never);
    const http = new HttpTransport({ fetch: mock.fetch });
    const promise = http.request('GET', '/v1/slow', { timeoutMs: 250 });
    const assertion = expect(promise).rejects.toBeInstanceOf(FakeDreamTimeoutError);
    await vi.advanceTimersByTimeAsync(250);
    await assertion;
  });

  it('uses the configured timeout', async () => {
    vi.useFakeTimers();
    const mock = new FetchMock().enqueue(abortAwareReply() as never);
    const http = new HttpTransport({ fetch: mock.fetch, timeoutMs: 500 });
    const promise = http.request('GET', '/v1/slow');
    const assertion = expect(promise).rejects.toMatchObject({ timeoutMs: 500 });
    await vi.advanceTimersByTimeAsync(500);
    await assertion;
  });

  it('rejects an already aborted external signal before fetching', async () => {
    const mock = new FetchMock();
    const http = new HttpTransport({ fetch: mock.fetch });
    const controller = new AbortController();
    const reason = new Error('cancelled');
    controller.abort(reason);
    await expect(
      http.request('GET', '/v1/health', { signal: controller.signal }),
    ).rejects.toBe(reason);
    expect(mock.count).toBe(0);
  });

  it('rejects when the external signal aborts during fetch', async () => {
    const mock = new FetchMock().enqueue(abortAwareReply() as never);
    const http = new HttpTransport({
      fetch: mock.fetch,
      timeoutMs: 60_000,
    });
    const controller = new AbortController();
    const promise = http.request('GET', '/v1/slow', { signal: controller.signal });
    const reason = new Error('stop');
    controller.abort(reason);
    await expect(promise).rejects.toBe(reason);
  });

  it('rejects a constructor whose fetch implementation is not a function', () => {
    expect(
      () =>
        new HttpTransport({
          fetch: 'not a function' as unknown as FetchLike,
        }),
    ).toThrow('fetch is not available');
  });
});

describe('HttpTransport.stream', () => {
  it('opens an NDJSON stream with the right headers', async () => {
    const mock = new FetchMock().enqueue(ndjsonResponse(['{"event":"heartbeat"}\n']));
    const http = new HttpTransport({
      fetch: mock.fetch,
      headers: { 'X-Base': 'base' },
      credentials: 'include',
    });
    const response = await http.stream('/v1/events', {
      query: { cursor: 'abc' },
      headers: { 'X-Call': 'call' },
    });
    expect(response.status).toBe(200);
    expect(mock.last.url).toBe('http://127.0.0.1:8899/v1/events?cursor=abc');
    expect(mock.last.init.method).toBe('GET');
    expect(mock.last.headers.accept).toBe('application/x-ndjson');
    expect(mock.last.headers['x-base']).toBe('base');
    expect(mock.last.headers['x-call']).toBe('call');
    expect(mock.last.init.credentials).toBe('include');
  });

  it('does not replace an explicit Accept header on a stream', async () => {
    const mock = new FetchMock().enqueue(ndjsonResponse([]));
    const http = new HttpTransport({ fetch: mock.fetch });
    await http.stream('/v1/events', { headers: { Accept: 'text/plain' } });
    expect(mock.last.headers.accept).toBe('text/plain');
  });

  it('rejects an already aborted stream signal before fetching', async () => {
    const mock = new FetchMock();
    const http = new HttpTransport({ fetch: mock.fetch });
    const controller = new AbortController();
    const reason = new Error('stop');
    controller.abort(reason);
    await expect(http.stream('/v1/events', { signal: controller.signal })).rejects.toBe(
      reason,
    );
    expect(mock.count).toBe(0);
  });

  it('wraps a stream fetch rejection as a network error', async () => {
    const cause = new TypeError('refused');
    const mock = new FetchMock().enqueue(cause);
    const http = new HttpTransport({ fetch: mock.fetch });
    const error = await http.stream('/v1/events').catch((value: unknown) => value);
    expect(error).toBeInstanceOf(FakeDreamNetworkError);
    expect((error as FakeDreamNetworkError).message).toBe(
      'event stream could not be opened',
    );
    expect((error as FakeDreamNetworkError).cause).toBe(cause);
  });

  it('rejects when the external signal aborts while opening the stream', async () => {
    const mock = new FetchMock().enqueue(abortAwareReply() as never);
    const http = new HttpTransport({ fetch: mock.fetch });
    const controller = new AbortController();
    const promise = http.stream('/v1/events', { signal: controller.signal });
    const reason = new Error('stop stream');
    controller.abort(reason);
    await expect(promise).rejects.toBe(reason);
  });

  it('turns a non-ok API error envelope into an API error', async () => {
    const mock = new FetchMock().enqueue(
      jsonError({ code: 'kNotImplemented', number: 2005, message: 'disabled' }, 501),
    );
    const http = new HttpTransport({ fetch: mock.fetch });
    const error = await http.stream('/v1/events').catch((value: unknown) => value);
    expect(error).toBeInstanceOf(FakeDreamApiError);
    expect((error as FakeDreamApiError).code).toBe('kNotImplemented');
  });

  it('rejects a non-ok response that carries a success envelope', async () => {
    const mock = new FetchMock().enqueue(jsonOk({}, 500));
    const http = new HttpTransport({ fetch: mock.fetch });
    await expect(http.stream('/v1/events')).rejects.toThrow(
      'non-2xx response carried a success envelope',
    );
  });

  it('rejects a non-ok response with a malformed body', async () => {
    const mock = new FetchMock().enqueue(textResponse('<html>bad</html>', 500));
    const http = new HttpTransport({ fetch: mock.fetch });
    await expect(http.stream('/v1/events')).rejects.toBeInstanceOf(
      FakeDreamProtocolError,
    );
  });

  it('lets a per-request credentials override win', async () => {
    const mock = new FetchMock().enqueue(ndjsonResponse([]));
    const http = new HttpTransport({
      fetch: mock.fetch,
      credentials: 'include',
    });
    await http.stream('/v1/events', { credentials: 'same-origin' });
    expect(mock.last.init.credentials).toBe('same-origin');
  });

  it('omits credentials when none are configured', async () => {
    const mock = new FetchMock().enqueue(ndjsonResponse([]));
    const http = new HttpTransport({ fetch: mock.fetch });
    await http.stream('/v1/events');
    expect(mock.last.init.credentials).toBeUndefined();
  });
});
