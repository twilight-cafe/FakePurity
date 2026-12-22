import type { FetchLike } from '../../src/http/transport';

export interface RequestRecord {
  url: string;
  init: RequestInit;
  headers: Record<string, string>;
  body: BodyInit | null | undefined;
}

export type MockReply =
  | Response
  | Error
  | ((record: RequestRecord) => Response | Promise<Response>);

export class FetchMock {
  readonly requests: RequestRecord[] = [];
  private readonly replies: MockReply[] = [];

  readonly fetch: FetchLike = async (input, init = {}) => {
    const record: RequestRecord = {
      url: String(input),
      init,
      headers: headersToRecord(init.headers),
      body: init.body,
    };
    this.requests.push(record);
    const reply = this.replies.shift();
    if (reply === undefined) throw new Error(`no mock reply queued for ${record.url}`);
    if (reply instanceof Error) throw reply;
    if (typeof reply === 'function') return reply(record);
    return reply;
  };

  enqueue(...replies: MockReply[]): this {
    this.replies.push(...replies);
    return this;
  }

  get last(): RequestRecord {
    const record = this.requests[this.requests.length - 1];
    if (record === undefined) throw new Error('no request recorded');
    return record;
  }

  get count(): number {
    return this.requests.length;
  }
}

export function headersToRecord(headers: HeadersInit | undefined): Record<string, string> {
  if (headers === undefined) return {};
  if (headers instanceof Headers) return Object.fromEntries(headers.entries());
  if (Array.isArray(headers)) return Object.fromEntries(headers);
  return { ...headers };
}

export function jsonOk(data: unknown, status = 200): Response {
  return new Response(JSON.stringify({ ok: true, data }), {
    status,
    headers: { 'content-type': 'application/json' },
  });
}

export function jsonError(
  error: { code: string; number: number; message: string; detail?: string },
  status: number,
  exitCode?: number,
): Response {
  return new Response(JSON.stringify({ ok: false, error, exit_code: exitCode }), {
    status,
    headers: { 'content-type': 'application/json' },
  });
}

export function textResponse(body: string, status = 200, contentType = 'text/plain'): Response {
  return new Response(body, { status, headers: { 'content-type': contentType } });
}

export function deferred<T>() {
  let resolve: (value: T) => void = () => {};
  let reject: (reason: unknown) => void = () => {};
  const promise = new Promise<T>((res, rej) => {
    resolve = res;
    reject = rej;
  });
  return { promise, resolve, reject };
}
