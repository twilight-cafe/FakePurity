import { DEFAULT_BASE_URL } from '../constants';
import {
  FakeDreamError,
  FakeDreamNetworkError,
  FakeDreamTimeoutError,
  FakeDreamValidationError,
} from '../errors';
import { abortReason } from '../util/type-guards';
import { encodePathSegment, joinUrl, normalizeBaseUrl } from './base-url';
import { buildQuery, type QueryValue } from './query';
import { parseJsonResponse } from './response';
import { linkSignals } from './signal';

export type FetchLike = (input: RequestInfo | URL, init?: RequestInit) => Promise<Response>;

export interface TransportConfig {
  baseUrl?: string;
  fetch?: FetchLike;
  headers?: Record<string, string>;
  credentials?: RequestCredentials;
  timeoutMs?: number;
}

export interface TransportRequestOptions {
  query?: Record<string, QueryValue>;
  headers?: Record<string, string>;
  signal?: AbortSignal;
  timeoutMs?: number;
  credentials?: RequestCredentials;
  json?: unknown;
  body?: BodyInit;
  contentType?: string;
}

function validateTimeout(timeoutMs: number): number {
  if (!Number.isInteger(timeoutMs) || timeoutMs < 0) {
    throw new FakeDreamValidationError('timeoutMs must be an integer >= 0', 'timeoutMs');
  }
  return timeoutMs;
}

export class HttpTransport {
  readonly baseUrl: string;
  private readonly fetchImpl: FetchLike;
  private readonly headers: Record<string, string>;
  private readonly credentials?: RequestCredentials;
  private readonly timeoutMs: number;

  constructor(config: TransportConfig = {}) {
    this.baseUrl = normalizeBaseUrl(config.baseUrl ?? DEFAULT_BASE_URL);
    const globalFetch = (globalThis as typeof globalThis & { fetch?: FetchLike }).fetch;
    const fetchImpl = config.fetch ?? globalFetch;
    if (typeof fetchImpl !== 'function') {
      throw new FakeDreamValidationError('fetch is not available in this environment', 'fetch');
    }
    // Browsers reject `window.fetch` when it runs as a method of another object
    // ("Illegal invocation"); binding it to the global keeps both call sites legal.
    this.fetchImpl = fetchImpl.bind(globalThis);
    this.headers = { ...(config.headers ?? {}) };
    this.credentials = config.credentials;
    this.timeoutMs = validateTimeout(config.timeoutMs ?? 0);
  }

  async request<T>(
    method: string,
    path: string,
    options: TransportRequestOptions = {},
  ): Promise<T> {
    const timeoutMs = validateTimeout(options.timeoutMs ?? this.timeoutMs);
    const linked = linkSignals(options.signal, timeoutMs);
    try {
      if (linked.signal.aborted) {
        throw abortReason(linked.signal);
      }
      const response = await this.fetchResponse(method, path, options, linked.signal);
      if (method.toUpperCase() === 'HEAD') return undefined as T;
      return (await parseJsonResponse(response)) as T;
    } catch (error) {
      if (linked.timedOut()) throw new FakeDreamTimeoutError(timeoutMs);
      if (linked.signal.aborted) throw abortReason(linked.signal);
      if (error instanceof FakeDreamError) throw error;
      throw new FakeDreamNetworkError('response could not be read', {
        cause: error,
      });
    } finally {
      linked.cleanup();
    }
  }

  async stream(path: string, options: TransportRequestOptions = {}): Promise<Response> {
    if (options.signal?.aborted) throw abortReason(options.signal);
    const url = this.url(path, options.query);
    const headers = this.headersFor(options, 'application/x-ndjson');
    let response: Response;
    try {
      const credentials = options.credentials ?? this.credentials;
      const init: RequestInit = {
        method: 'GET',
        headers,
        signal: options.signal,
      };
      if (credentials !== undefined) init.credentials = credentials;
      response = await this.fetchImpl(url, init);
    } catch (error) {
      if (options.signal?.aborted) throw abortReason(options.signal);
      throw new FakeDreamNetworkError('event stream could not be opened', { cause: error });
    }
    if (!response.ok) await parseJsonResponse(response);
    return response;
  }

  private async fetchResponse(
    method: string,
    path: string,
    options: TransportRequestOptions,
    signal: AbortSignal,
  ): Promise<Response> {
    const url = this.url(path, options.query);
    const headers = this.headersFor(options, 'application/json');
    if (options.json !== undefined) {
      if (!headers['content-type']) headers['content-type'] = 'application/json';
    } else if (options.contentType !== undefined && !headers['content-type']) {
      headers['content-type'] = options.contentType;
    }
    const init: RequestInit = {
      method: method.toUpperCase(),
      headers,
      signal,
    };
    const body = this.encodeBody(options);
    if (body !== undefined) init.body = body;
    const credentials = options.credentials ?? this.credentials;
    if (credentials !== undefined) init.credentials = credentials;
    try {
      return await this.fetchImpl(url, init);
    } catch (error) {
      if (signal.aborted) throw abortReason(signal);
      throw new FakeDreamNetworkError('network request failed', { cause: error });
    }
  }

  private headersFor(
    options: TransportRequestOptions,
    defaultAccept: string,
  ): Record<string, string> {
    const headers = new Headers(this.headers);
    for (const [key, value] of Object.entries(options.headers ?? {})) {
      headers.set(key, value);
    }
    if (!headers.has('Accept')) headers.set('Accept', defaultAccept);
    return Object.fromEntries(headers.entries());
  }

  private encodeBody(options: TransportRequestOptions): BodyInit | undefined {
    if (options.json !== undefined) {
      let encoded: string | undefined;
      try {
        encoded = JSON.stringify(options.json);
      } catch {
        throw new FakeDreamValidationError('request body is not JSON serialisable', 'json');
      }
      if (encoded === undefined) {
        throw new FakeDreamValidationError('request body is not JSON serialisable', 'json');
      }
      return encoded;
    }
    return options.body;
  }

  private url(path: string, query?: Record<string, QueryValue>): string {
    const normalized = path.startsWith('/') ? path : `/${path}`;
    return `${joinUrl(this.baseUrl, normalized)}${buildQuery(query ?? {})}`;
  }
}

export { encodePathSegment };
