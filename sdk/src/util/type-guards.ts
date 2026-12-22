import type { ApiErrorPayload } from '../types/common';

export function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === 'object' && value !== null && !Array.isArray(value);
}

export function isApiErrorPayload(value: unknown): value is ApiErrorPayload {
  if (!isRecord(value)) return false;
  if (typeof value.code !== 'string') return false;
  if (typeof value.number !== 'number') return false;
  if (typeof value.message !== 'string') return false;
  if (value.detail !== undefined && typeof value.detail !== 'string') return false;
  return true;
}

export function isBlob(value: unknown): value is Blob {
  return typeof Blob !== 'undefined' && value instanceof Blob;
}

export function abortReason(signal: AbortSignal): unknown {
  if (signal.reason !== undefined) return signal.reason;
  const error = new Error('This operation was aborted');
  error.name = 'AbortError';
  return error;
}
