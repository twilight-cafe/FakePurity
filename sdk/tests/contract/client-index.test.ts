import { describe, expect, it, vi } from 'vitest';
import {
  FakeDreamClient,
  createFakeDreamClient,
  FakeDreamApiError,
  FakeDreamError,
  FakeDreamNetworkError,
  FakeDreamProtocolError,
  FakeDreamTimeoutError,
  FakeDreamValidationError,
  HttpTransport,
  DEFAULT_BASE_URL,
  MAX_UPLOAD_BYTES,
  PACKAGE_VERSION,
  ERROR_CODES,
  PAGE_LIMITS,
  SPLITS,
  JOB_STATUSES,
  VOTING_STRATEGIES,
  SEARCH_STRATEGIES,
  LIBRARIES,
  DEVICES,
  UPLOAD_TARGETS,
  buildQuery,
  encodePathSegment,
  joinUrl,
  normalizeBaseUrl,
  parseEnvelope,
  parseJsonResponse,
  parseEventLine,
  readNdjson,
  resolvePagination,
  errorCodeName,
  exitCodeForErrorCode,
  httpStatusForErrorCode,
  apiErrorFromPayload,
} from '../../src/index';
import { EventsResource } from '../../src/resources/events';
import { CommandsResource } from '../../src/resources/commands';
import { DataResource } from '../../src/resources/data';
import { InferencesResource } from '../../src/resources/inferences';
import { JobsResource } from '../../src/resources/jobs';
import { ModelsResource } from '../../src/resources/models';
import { ScriptsResource } from '../../src/resources/scripts';
import { SearchResource } from '../../src/resources/search';
import { SystemResource } from '../../src/resources/system';
import { WorkspacesResource } from '../../src/resources/workspaces';
import { FetchMock, jsonOk } from '../support/fetch-mock';

describe('FakeDreamClient', () => {
  it('uses the default base URL', () => {
    const mock = new FetchMock();
    const client = new FakeDreamClient({ fetch: mock.fetch });
    expect(client.baseUrl).toBe(DEFAULT_BASE_URL);
  });

  it('normalizes the configured base URL', () => {
    const mock = new FetchMock();
    const client = new FakeDreamClient({
      baseUrl: 'localhost:9000/api/',
      fetch: mock.fetch,
    });
    expect(client.baseUrl).toBe('http://localhost:9000/api');
  });

  it('constructs every resource exactly once', () => {
    const mock = new FetchMock();
    const client = new FakeDreamClient({ fetch: mock.fetch });
    expect(client.system).toBeInstanceOf(SystemResource);
    expect(client.workspaces).toBeInstanceOf(WorkspacesResource);
    expect(client.models).toBeInstanceOf(ModelsResource);
    expect(client.jobs).toBeInstanceOf(JobsResource);
    expect(client.inferences).toBeInstanceOf(InferencesResource);
    expect(client.data).toBeInstanceOf(DataResource);
    expect(client.scripts).toBeInstanceOf(ScriptsResource);
    expect(client.search).toBeInstanceOf(SearchResource);
    expect(client.commands).toBeInstanceOf(CommandsResource);
    expect(client.events).toBeInstanceOf(EventsResource);
  });

  it('creates a client through the factory', () => {
    const mock = new FetchMock();
    const client = createFakeDreamClient({ fetch: mock.fetch });
    expect(client).toBeInstanceOf(FakeDreamClient);
    expect(client.baseUrl).toBe(DEFAULT_BASE_URL);
  });

  it('uses the global fetch when none is injected', async () => {
    const mock = new FetchMock();
    vi.stubGlobal('fetch', mock.fetch);
    mock.enqueue(jsonOk({ status: 'ok' }));
    const client = new FakeDreamClient();
    const health = await client.system.health();
    expect(health.status).toBe('ok');
    vi.unstubAllGlobals();
  });

  it('runs concurrent requests independently', async () => {
    const mock = new FetchMock()
      .enqueue(jsonOk({ status: 'ok' }))
      .enqueue(jsonOk({ version: '1.0.0' }));
    const client = new FakeDreamClient({ fetch: mock.fetch });
    const [health, version] = await Promise.all([
      client.system.health(),
      client.system.version(),
    ]);
    expect(health.status).toBe('ok');
    expect(version.version).toBe('1.0.0');
    expect(mock.count).toBe(2);
  });

  it('keeps two clients independent', () => {
    const first = new FakeDreamClient({ baseUrl: 'http://a.test', fetch: new FetchMock().fetch });
    const second = new FakeDreamClient({ baseUrl: 'http://b.test', fetch: new FetchMock().fetch });
    expect(first.baseUrl).toBe('http://a.test');
    expect(second.baseUrl).toBe('http://b.test');
  });
});

describe('public exports', () => {
  it('exports the error classes', () => {
    expect(FakeDreamError).toBeTypeOf('function');
    expect(FakeDreamApiError).toBeTypeOf('function');
    expect(FakeDreamNetworkError).toBeTypeOf('function');
    expect(FakeDreamProtocolError).toBeTypeOf('function');
    expect(FakeDreamTimeoutError).toBeTypeOf('function');
    expect(FakeDreamValidationError).toBeTypeOf('function');
  });

  it('exports constants', () => {
    expect(PACKAGE_VERSION).toBe('2.1.0');
    expect(DEFAULT_BASE_URL).toBe('http://127.0.0.1:8899');
    expect(MAX_UPLOAD_BYTES).toBe(64 * 1024 * 1024);
    expect(ERROR_CODES.kNotFound.number).toBe(1001);
    expect(PAGE_LIMITS.history.maxLimit).toBe(100);
    expect(SPLITS).toContain('train');
    expect(JOB_STATUSES).toContain('succeeded');
    expect(VOTING_STRATEGIES).toContain('majority');
    expect(SEARCH_STRATEGIES).toContain('bayesian');
    expect(SEARCH_STRATEGIES).toContain('perpetual-csa');
    expect(SEARCH_STRATEGIES).toContain('quantum-annealing');
    expect(LIBRARIES).toContain('torch');
    expect(DEVICES).toContain('cuda');
    expect(UPLOAD_TARGETS).toContain('meta/scripts');
  });

  it('exports HTTP helpers', () => {
    expect(normalizeBaseUrl('localhost:8899')).toBe('http://localhost:8899');
    expect(joinUrl('http://h', '/v1')).toBe('http://h/v1');
    expect(encodePathSegment('a b')).toBe('a%20b');
    expect(buildQuery({ a: 1 })).toBe('?a=1');
    expect(resolvePagination({ limit: 5 }, 'models')).toEqual({ limit: 5 });
    expect(HttpTransport).toBeTypeOf('function');
    expect(parseEnvelope({ ok: true, data: 1 }, 200)).toBe(1);
    expect(parseJsonResponse).toBeTypeOf('function');
    expect(parseEventLine('{"event":"heartbeat"}')).toEqual({ event: 'heartbeat' });
    expect(readNdjson).toBeTypeOf('function');
  });

  it('exports error helpers', () => {
    expect(errorCodeName(1000)).toBe('kInvalidArgument');
    expect(httpStatusForErrorCode(1001)).toBe(404);
    expect(exitCodeForErrorCode(1002)).toBe(3);
    expect(
      apiErrorFromPayload({ code: 'kInternal', number: 5000, message: 'x' }, 500),
    ).toBeInstanceOf(FakeDreamApiError);
  });
});
