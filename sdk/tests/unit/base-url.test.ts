import { describe, expect, it } from 'vitest';
import {
  encodePathSegment,
  joinUrl,
  normalizeBaseUrl,
} from '../../src/http/base-url';
import { FakeDreamValidationError } from '../../src/errors';

const NORMALIZE_CASES = [
  ['http://127.0.0.1:8899/', 'http://127.0.0.1:8899'],
  ['https://example.com/api/v1/', 'https://example.com/api/v1'],
  ['HTTP://Example.COM/API', 'http://example.com/API'],
  ['https://example.com:443/api', 'https://example.com/api'],
  ['localhost:8899', 'http://localhost:8899'],
  ['127.0.0.1:8899/base/', 'http://127.0.0.1:8899/base'],
  ['/api/', '/api'],
  ['/', ''],
  ['  http://localhost:8899/  ', 'http://localhost:8899'],
  ['http://[::1]:8899/', 'http://[::1]:8899'],
  ['http://example.com/a%20b/', 'http://example.com/a%20b'],
] as const;

const REJECT_CASES = [
  ['', 'baseUrl must not be empty'],
  ['   ', FakeDreamValidationError],
  ['//example.com/api', 'protocol-relative'],
  ['http://example.com/api?x=1', 'query or hash'],
  ['http://example.com/api#top', 'query or hash'],
  ['ftp://example.com/api', 'must use http or https'],
  ['http://user:secret@example.com', 'credentials'],
  ['http://[::1', 'not a valid URL'],
  ['::bad::', FakeDreamValidationError],
  ['http://:80', FakeDreamValidationError],
] as const;

const JOIN_CASES = [
  ['http://host:8899', '/v1/health', 'http://host:8899/v1/health'],
  ['http://host:8899', 'v1/health', 'http://host:8899/v1/health'],
  ['', '/v1/health', '/v1/health'],
  ['/api', '/v1/health', '/api/v1/health'],
  ['/api/', 'v1/health', '/api//v1/health'],
  ['http://host:8899/base/', '/v1/health', 'http://host:8899/base//v1/health'],
] as const;

const ENCODE_CASES = [
  ['demo-01', 'demo-01'],
  ['my workspace', 'my%20workspace'],
  ['a/b', 'a%2Fb'],
  ['数据', '%E6%95%B0%E6%8D%AE'],
  ['a#b?c', 'a%23b%3Fc'],
  ['a b/c', 'a%20b%2Fc'],
  ['UP', 'UP'],
  ['0', '0'],
] as const;

describe('normalizeBaseUrl', () => {
  it.each(NORMALIZE_CASES)('normalizes %s to %s', (input, expected) => {
    expect(normalizeBaseUrl(input)).toBe(expected);
    if (expected !== '') {
      expect(normalizeBaseUrl(expected)).toBe(expected);
    }
    expect(normalizeBaseUrl(input)).not.toContain('%20%20');
  });

  it.each(REJECT_CASES)('rejects %s', (input, message) => {
    expect(() => normalizeBaseUrl(input)).toThrow(message);
    expect(() => normalizeBaseUrl(input)).toThrow();
  });

  it('rejects a non-string value at runtime', () => {
    const value = null as unknown as string;
    expect(() => normalizeBaseUrl(value)).toThrow('baseUrl must be a string');
    expect(() => normalizeBaseUrl(value)).toThrow(FakeDreamValidationError);
  });
});

describe('joinUrl', () => {
  it.each(JOIN_CASES)('joins %s and %s', (base, path, expected) => {
    expect(joinUrl(base, path)).toBe(expected);
    expect(joinUrl(base, path).startsWith('/')).toBe(expected.startsWith('/'));
    expect(joinUrl(base, path)).toBe(joinUrl(base, path));
  });
});

describe('encodePathSegment', () => {
  it.each(ENCODE_CASES)('encodes %s', (input, expected) => {
    expect(encodePathSegment(input)).toBe(expected);
    expect(encodePathSegment(input)).toBe(encodePathSegment(input));
    expect(encodePathSegment(input)).not.toContain('/');
  });

  it('rejects an empty segment', () => {
    expect(() => encodePathSegment('')).toThrow('path segment must not be empty');
    expect(() => encodePathSegment('')).toThrow(FakeDreamValidationError);
  });

  it('rejects a non-string segment', () => {
    const value = 7 as unknown as string;
    expect(() => encodePathSegment(value)).toThrow('path segment must not be empty');
    expect(() => encodePathSegment(value)).toThrow();
  });
});
