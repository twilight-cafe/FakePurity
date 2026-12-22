import { describe, expect, it } from 'vitest';
import {
  AlgorithmUnavailableError,
  DeviceUnavailableError,
  FakeDreamApiError,
  FakeDreamError,
  FakeDreamNetworkError,
  FakeDreamProtocolError,
  FakeDreamTimeoutError,
  FakeDreamValidationError,
  ScriptRejectedError,
  apiErrorFromPayload,
  errorCodeName,
  exitCodeForErrorCode,
  httpStatusForErrorCode,
} from '../../src/errors';
import { ERROR_CODES } from '../../src/constants';

describe('error classes', () => {
  it('uses the subclass name on the base error', () => {
    const error = new FakeDreamError('boom');
    expect(error).toBeInstanceOf(Error);
    expect(error.name).toBe('FakeDreamError');
    expect(error.message).toBe('boom');
  });

  it('preserves a cause on the base error', () => {
    const cause = new Error('root');
    const error = new FakeDreamError('wrapped', { cause });
    expect(error.cause).toBe(cause);
  });

  it('creates an API error with every field', () => {
    const cause = new Error('source');
    const error = new FakeDreamApiError({
      code: 'kNotFound',
      number: 1001,
      message: 'missing',
      httpStatus: 404,
      detail: 'create it first',
      exitCode: 3,
      cause,
    });
    expect(error).toBeInstanceOf(FakeDreamError);
    expect(error.name).toBe('FakeDreamApiError');
    expect(error.code).toBe('kNotFound');
    expect(error.number).toBe(1001);
    expect(error.httpStatus).toBe(404);
    expect(error.detail).toBe('create it first');
    expect(error.exitCode).toBe(3);
    expect(error.cause).toBe(cause);
  });

  it('leaves optional API error fields undefined', () => {
    const error = new FakeDreamApiError({
      code: 'kInternal',
      number: 5000,
      message: 'internal',
      httpStatus: 500,
    });
    expect(error.detail).toBeUndefined();
    expect(error.exitCode).toBeUndefined();
    expect(error.cause).toBeUndefined();
  });

  it('compares the symbolic API error code', () => {
    const error = new FakeDreamApiError({
      code: 'kConflict',
      number: 1002,
      message: 'exists',
      httpStatus: 409,
    });
    expect(error.is('kConflict')).toBe(true);
    expect(error.is('kNotFound')).toBe(false);
  });

  it('creates a network error with the default message', () => {
    const error = new FakeDreamNetworkError();
    expect(error.message).toBe('network request failed');
    expect(error.name).toBe('FakeDreamNetworkError');
  });

  it('creates a network error with a custom message and cause', () => {
    const cause = new TypeError('socket');
    const error = new FakeDreamNetworkError('cannot connect', { cause });
    expect(error.message).toBe('cannot connect');
    expect(error.cause).toBe(cause);
  });

  it('creates a protocol error without an init', () => {
    const error = new FakeDreamProtocolError('bad payload');
    expect(error.status).toBeUndefined();
    expect(error.body).toBeUndefined();
    expect(error.cause).toBeUndefined();
  });

  it('creates a protocol error with status, body and cause', () => {
    const cause = new SyntaxError('json');
    const error = new FakeDreamProtocolError('bad json', {
      status: 200,
      body: '{oops',
      cause,
    });
    expect(error.status).toBe(200);
    expect(error.body).toBe('{oops');
    expect(error.cause).toBe(cause);
  });

  it('creates a timeout error with the timeout value', () => {
    const error = new FakeDreamTimeoutError(2500);
    expect(error.timeoutMs).toBe(2500);
    expect(error.message).toContain('2500');
    expect(error.name).toBe('FakeDreamTimeoutError');
  });

  it('creates a validation error with a parameter name', () => {
    const error = new FakeDreamValidationError('bad value', 'limit');
    expect(error.parameter).toBe('limit');
    expect(error.message).toBe('bad value');
  });

  it('creates a validation error without a parameter name', () => {
    const error = new FakeDreamValidationError('bad value');
    expect(error.parameter).toBeUndefined();
  });
});

describe('error code helpers', () => {
  it('maps every known numeric code back to its name', () => {
    for (const [name, value] of Object.entries(ERROR_CODES)) {
      expect(errorCodeName(value.number)).toBe(name);
    }
  });

  it('returns kUnknown for an unknown numeric code', () => {
    expect(errorCodeName(4242)).toBe('kUnknown');
    expect(errorCodeName(0)).toBe('kUnknown');
  });

  it('returns the documented HTTP status for every error', () => {
    expect(httpStatusForErrorCode(1000)).toBe(400);
    expect(httpStatusForErrorCode(1001)).toBe(404);
    expect(httpStatusForErrorCode(1002)).toBe(409);
    expect(httpStatusForErrorCode(1003)).toBe(400);
    expect(httpStatusForErrorCode(1004)).toBe(500);
    expect(httpStatusForErrorCode(1005)).toBe(500);
    expect(httpStatusForErrorCode(2005)).toBe(501);
    expect(httpStatusForErrorCode(3000)).toBe(429);
    expect(httpStatusForErrorCode(5000)).toBe(500);
  });

  it('defaults an unknown numeric code to HTTP 500', () => {
    expect(httpStatusForErrorCode(9999)).toBe(500);
  });

  it('returns the documented exit codes', () => {
    expect(exitCodeForErrorCode(1000)).toBe(2);
    expect(exitCodeForErrorCode(1001)).toBe(3);
    expect(exitCodeForErrorCode(1004)).toBe(4);
    expect(exitCodeForErrorCode(2002)).toBe(6);
    expect(exitCodeForErrorCode(2001)).toBe(5);
  });

  it('defaults an unknown numeric code to exit code 5', () => {
    expect(exitCodeForErrorCode(9999)).toBe(5);
  });

  it('builds an API error from a payload', () => {
    const error = apiErrorFromPayload(
      {
        code: 'kNotFound',
        number: 1001,
        message: 'absent',
        detail: 'list first',
      },
      404,
    );
    expect(error).toBeInstanceOf(FakeDreamApiError);
    expect(error.httpStatus).toBe(404);
    expect(error.detail).toBe('list first');
    expect(error.exitCode).toBeUndefined();
  });

  it('builds an API error from a minimal payload', () => {
    const error = apiErrorFromPayload(
      { code: 'kInternal', number: 5000, message: 'boom' },
      500,
    );
    expect(error.detail).toBeUndefined();
  });

  it('passes a cause to the built API error', () => {
    const cause = new Error('root');
    const error = apiErrorFromPayload(
      { code: 'kInternal', number: 5000, message: 'boom' },
      500,
      cause,
    );
    expect(error.cause).toBe(cause);
  });
});


describe('capability and script errors', () => {
  it('names the unavailable algorithm', () => {
    const error = new AlgorithmUnavailableError('lightgbm/gbdt');
    expect(error.name).toBe('AlgorithmUnavailableError');
    expect(error.algorithm).toBe('lightgbm/gbdt');
    expect(error.message).toContain('lightgbm/gbdt');
  });

  it('names the unavailable device and algorithm', () => {
    const error = new DeviceUnavailableError('lightgbm/gbdt', 'webgpu');
    expect(error.name).toBe('DeviceUnavailableError');
    expect(error.device).toBe('webgpu');
    expect(error.message).toContain('webgpu');
    expect(error.message).toContain('lightgbm/gbdt');
  });

  it('carries the static-check rule and line when supplied', () => {
    const error = new ScriptRejectedError('banned global io', { rule: 'R1', line: 7 });
    expect(error.name).toBe('ScriptRejectedError');
    expect(error.rule).toBe('R1');
    expect(error.line).toBe(7);
  });

  it('leaves the optional script fields undefined', () => {
    const error = new ScriptRejectedError('rejected');
    expect(error.rule).toBeUndefined();
    expect(error.line).toBeUndefined();
  });
});
