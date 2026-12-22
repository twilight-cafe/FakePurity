import { describe, expect, it } from 'vitest';
import { buildQuery } from '../../src/http/query';

describe('buildQuery', () => {
  it('returns an empty string for no parameters', () => {
    expect(buildQuery({})).toBe('');
  });

  it('skips undefined and null values', () => {
    expect(buildQuery({ a: undefined, b: null, c: 'kept' })).toBe('?c=kept');
  });

  it('serializes strings and numbers', () => {
    expect(buildQuery({ name: 'demo', limit: 50 })).toBe('?name=demo&limit=50');
  });

  it('keeps zero as a value', () => {
    expect(buildQuery({ offset: 0 })).toBe('?offset=0');
  });

  it('serializes true as 1', () => {
    expect(buildQuery({ committed: true })).toBe('?committed=1');
  });

  it('serializes false as 0', () => {
    expect(buildQuery({ committed: false })).toBe('?committed=0');
  });

  it('uses repeated keys for arrays', () => {
    expect(buildQuery({ id: ['a', 'b', 3] })).toBe('?id=a&id=b&id=3');
  });

  it('ignores empty arrays', () => {
    expect(buildQuery({ id: [] })).toBe('');
  });

  it('encodes spaces', () => {
    expect(buildQuery({ q: 'hello world' })).toBe('?q=hello+world');
  });

  it('encodes unicode', () => {
    expect(buildQuery({ name: '数据' })).toBe('?name=%E6%95%B0%E6%8D%AE');
    expect([...new TextEncoder().encode('数据')]).toHaveLength(6);
  });

  it('encodes ampersands and equals signs', () => {
    expect(buildQuery({ expression: 'a=1 & b=2' })).toBe(
      '?expression=a%3D1+%26+b%3D2',
    );
  });

  it('preserves parameter ordering', () => {
    expect(buildQuery({ z: 1, a: 2, m: 3 })).toBe('?z=1&a=2&m=3');
  });

  it('encodes keys', () => {
    expect(buildQuery({ 'a b': 'c' })).toBe('?a+b=c');
  });

  it('keeps a boolean false array entry as false text', () => {
    expect(buildQuery({ flag: [true, false] })).toBe('?flag=true&flag=false');
  });

  it('serializes an empty string', () => {
    expect(buildQuery({ name: '' })).toBe('?name=');
    expect(buildQuery({})).toBe('');
  });

  it('serializes negative numbers', () => {
    expect(buildQuery({ delta: -4 })).toBe('?delta=-4');
  });

  it('serializes floating point numbers', () => {
    expect(buildQuery({ rate: 0.25 })).toBe('?rate=0.25');
  });
});
