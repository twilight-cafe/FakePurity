import { FakeDreamValidationError } from '../errors';

function stripTrailing(value: string): string {
  return value === '/' ? '' : value.replace(/\/+$/, '');
}

export function normalizeBaseUrl(input: string): string {
  if (typeof input !== 'string') {
    throw new FakeDreamValidationError('baseUrl must be a string', 'baseUrl');
  }
  const value = input.trim();
  if (value.length === 0) {
    throw new FakeDreamValidationError('baseUrl must not be empty', 'baseUrl');
  }
  if (value.startsWith('//')) {
    throw new FakeDreamValidationError('baseUrl must not be protocol-relative', 'baseUrl');
  }
  if (value.includes('?') || value.includes('#')) {
    throw new FakeDreamValidationError('baseUrl must not contain a query or hash', 'baseUrl');
  }
  const scheme = /^([a-z][a-z\d+.-]*):\/\//i.exec(value);
  if (scheme !== null) {
    const protocol = scheme[1].toLowerCase();
    if (protocol !== 'http' && protocol !== 'https') {
      throw new FakeDreamValidationError(`baseUrl must use http or https, not ${protocol}`, 'baseUrl');
    }
    return normalizeAbsolute(value);
  }
  if (value.startsWith('/')) {
    return stripTrailing(value);
  }
  return normalizeAbsolute(`http://${value}`);
}

function normalizeAbsolute(value: string): string {
  let url: URL;
  try {
    url = new URL(value);
  } catch (error) {
    throw new FakeDreamValidationError('baseUrl is not a valid URL', 'baseUrl');
  }
  if (url.username.length > 0 || url.password.length > 0) {
    throw new FakeDreamValidationError('baseUrl must not contain credentials', 'baseUrl');
  }
  return `${url.origin}${stripTrailing(url.pathname)}`;
}

export function joinUrl(baseUrl: string, path: string): string {
  const normalized = path.startsWith('/') ? path : `/${path}`;
  return `${baseUrl}${normalized}`;
}

export function encodePathSegment(value: string): string {
  if (typeof value !== 'string' || value.length === 0) {
    throw new FakeDreamValidationError('path segment must not be empty', 'path');
  }
  return encodeURIComponent(value);
}
