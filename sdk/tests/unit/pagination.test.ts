import { describe, expect, it } from 'vitest';
import { resolvePagination, type PaginationInput } from '../../src/http/pagination';
import type { PageLimitEndpoint } from '../../src/constants';
import { FakeDreamValidationError } from '../../src/errors';

const maximums: Array<[PageLimitEndpoint, number]> = [
  ['models', 500],
  ['jobs', 500],
  ['inferences', 500],
  ['evaluation', 5000],
  ['inferenceRows', 5000],
  ['handoff', 5000],
  ['history', 100],
  ['search', 5000],
];

describe('resolvePagination', () => {
  it('returns an empty object when no pagination is requested', () => {
    expect(resolvePagination(undefined, 'models')).toEqual({});
    expect(resolvePagination({}, 'models')).toEqual({});
  });

  it('maps offset and limit unchanged', () => {
    expect(resolvePagination({ offset: 20, limit: 40 }, 'models')).toEqual({
      offset: 20,
      limit: 40,
    });
  });

  it('accepts offset zero', () => {
    expect(resolvePagination({ offset: 0 }, 'models')).toEqual({ offset: 0 });
  });

  it('accepts a limit of one', () => {
    expect(resolvePagination({ limit: 1 }, 'models')).toEqual({ limit: 1 });
  });

  it('maps page and pageSize to page and page_size', () => {
    expect(resolvePagination({ page: 3, pageSize: 25 }, 'models')).toEqual({
      page: 3,
      page_size: 25,
    });
  });

  it('accepts a page without a pageSize', () => {
    expect(resolvePagination({ page: 2 }, 'models')).toEqual({ page: 2 });
  });

  it('accepts a pageSize without a page', () => {
    expect(resolvePagination({ pageSize: 10 }, 'models')).toEqual({ page_size: 10 });
  });

  it('rejects mixing offset and page', () => {
    expect(() => resolvePagination({ offset: 0, page: 1 }, 'models')).toThrow(
      'use either offset/limit or page/pageSize, not both',
    );
  });

  it('rejects mixing limit and pageSize', () => {
    expect(() => resolvePagination({ limit: 10, pageSize: 10 }, 'models')).toThrow(
      FakeDreamValidationError,
    );
  });

  it('rejects mixing offset and pageSize', () => {
    expect(() => resolvePagination({ offset: 0, pageSize: 10 }, 'models')).toThrow(
      FakeDreamValidationError,
    );
  });

  it('rejects a negative offset', () => {
    expect(() => resolvePagination({ offset: -1 }, 'models')).toThrow(
      'offset must be an integer >= 0',
    );
  });

  it('rejects a fractional offset', () => {
    expect(() => resolvePagination({ offset: 1.5 }, 'models')).toThrow(
      FakeDreamValidationError,
    );
  });

  it('rejects a NaN offset', () => {
    expect(() => resolvePagination({ offset: Number.NaN }, 'models')).toThrow(
      FakeDreamValidationError,
    );
  });

  it('rejects an infinite offset', () => {
    expect(() => resolvePagination({ offset: Number.POSITIVE_INFINITY }, 'models')).toThrow(
      FakeDreamValidationError,
    );
  });

  it('rejects a zero limit', () => {
    expect(() => resolvePagination({ limit: 0 }, 'models')).toThrow(
      'limit must be an integer >= 1',
    );
  });

  it('rejects a fractional limit', () => {
    expect(() => resolvePagination({ limit: 2.5 }, 'models')).toThrow(
      FakeDreamValidationError,
    );
  });

  it('rejects a zero page', () => {
    expect(() => resolvePagination({ page: 0 }, 'models')).toThrow(
      'page must be an integer >= 1',
    );
  });

  it('rejects a fractional page', () => {
    expect(() => resolvePagination({ page: 1.2 }, 'models')).toThrow(
      FakeDreamValidationError,
    );
  });

  it('rejects a zero pageSize', () => {
    expect(() => resolvePagination({ pageSize: 0 }, 'models')).toThrow(
      'pageSize must be an integer >= 1',
    );
  });

  it('rejects a fractional pageSize', () => {
    expect(() => resolvePagination({ pageSize: 2.2 }, 'models')).toThrow(
      FakeDreamValidationError,
    );
  });

  it.each(maximums)('accepts the maximum limit for %s', (endpoint, maximum) => {
    expect(resolvePagination({ limit: maximum }, endpoint)).toEqual({ limit: maximum });
    expect(resolvePagination({ pageSize: maximum }, endpoint)).toEqual({
      page_size: maximum,
    });
  });

  it.each(maximums)('rejects one above the maximum limit for %s', (endpoint, maximum) => {
    expect(() => resolvePagination({ limit: maximum + 1 }, endpoint)).toThrow(
      `limit must be <= ${maximum}`,
    );
    expect(() => resolvePagination({ pageSize: maximum + 1 }, endpoint)).toThrow(
      `pageSize must be <= ${maximum}`,
    );
  });

  it('allows a very large page number because pages have no upper bound', () => {
    expect(resolvePagination({ page: 1_000_000 }, 'models')).toEqual({ page: 1_000_000 });
  });

  it('allows a very large offset because offsets have no upper bound', () => {
    expect(resolvePagination({ offset: 2_000_000 }, 'models')).toEqual({
      offset: 2_000_000,
    });
  });

  it('exposes the input type for consumers', () => {
    const input: PaginationInput = { offset: 1, limit: 2 };
    expect(resolvePagination(input, 'jobs')).toEqual(input);
  });

  it('rejects a numeric string at runtime', () => {
    const input = { limit: '10' as unknown as number };
    expect(() => resolvePagination(input, 'models')).toThrow(FakeDreamValidationError);
  });
});
