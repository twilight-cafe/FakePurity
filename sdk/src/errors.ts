import {
  ERROR_CODE_BY_NUMBER,
  ERROR_CODES,
  type ErrorCodeName,
} from './constants';
import type { ApiErrorPayload } from './types/common';

export class FakeDreamError extends Error {
  constructor(message: string, options?: ErrorOptions) {
    super(message, options);
    this.name = 'FakeDreamError';
  }
}

export interface FakeDreamApiErrorInit {
  code: string;
  number: number;
  message: string;
  httpStatus: number;
  detail?: string;
  exitCode?: number;
  cause?: unknown;
}

export class FakeDreamApiError extends FakeDreamError {
  readonly code: string;
  readonly number: number;
  readonly httpStatus: number;
  readonly detail?: string;
  readonly exitCode?: number;

  constructor(init: FakeDreamApiErrorInit) {
    super(init.message, init.cause === undefined ? undefined : { cause: init.cause });
    this.name = 'FakeDreamApiError';
    this.code = init.code;
    this.number = init.number;
    this.httpStatus = init.httpStatus;
    this.detail = init.detail;
    this.exitCode = init.exitCode;
  }

  is(code: string): boolean {
    return this.code === code;
  }
}

export class FakeDreamNetworkError extends FakeDreamError {
  constructor(message = 'network request failed', options?: ErrorOptions) {
    super(message, options);
    this.name = 'FakeDreamNetworkError';
  }
}

export interface FakeDreamProtocolErrorInit {
  status?: number;
  body?: string;
  cause?: unknown;
}

export class FakeDreamProtocolError extends FakeDreamError {
  readonly status?: number;
  readonly body?: string;

  constructor(message: string, init: FakeDreamProtocolErrorInit = {}) {
    super(message, init.cause === undefined ? undefined : { cause: init.cause });
    this.name = 'FakeDreamProtocolError';
    this.status = init.status;
    this.body = init.body;
  }
}

export class FakeDreamTimeoutError extends FakeDreamError {
  readonly timeoutMs: number;

  constructor(timeoutMs: number) {
    super(`request timed out after ${timeoutMs} ms`);
    this.name = 'FakeDreamTimeoutError';
    this.timeoutMs = timeoutMs;
  }
}

export class FakeDreamValidationError extends FakeDreamError {
  readonly parameter?: string;

  constructor(message: string, parameter?: string) {
    super(message);
    this.name = 'FakeDreamValidationError';
    this.parameter = parameter;
  }
}

/**
 * The host did not declare the algorithm.  The SDK fails locally instead of
 * silently falling back to another host.
 */
export class AlgorithmUnavailableError extends FakeDreamError {
  readonly algorithm: string;

  constructor(algorithm: string, options?: ErrorOptions) {
    super(`algorithm '${algorithm}' is not declared by this host`, options);
    this.name = 'AlgorithmUnavailableError';
    this.algorithm = algorithm;
  }
}

/** `gpu=on` was requested for an algorithm without a GPU implementation. */
export class DeviceUnavailableError extends FakeDreamError {
  readonly algorithm: string;
  readonly device: string;

  constructor(algorithm: string, device: string, options?: ErrorOptions) {
    super(`device '${device}' is not available for algorithm '${algorithm}'`, options);
    this.name = 'DeviceUnavailableError';
    this.algorithm = algorithm;
    this.device = device;
  }
}

/** The script checker or the runtime sandbox refused the script. */
export class ScriptRejectedError extends FakeDreamError {
  readonly rule?: string;
  readonly line?: number;

  constructor(message: string, init: { rule?: string; line?: number } = {}) {
    super(message);
    this.name = 'ScriptRejectedError';
    if (init.rule !== undefined) this.rule = init.rule;
    if (init.line !== undefined) this.line = init.line;
  }
}

export function errorCodeName(number: number): ErrorCodeName | 'kUnknown' {
  return ERROR_CODE_BY_NUMBER[number] ?? 'kUnknown';
}

export function httpStatusForErrorCode(number: number): number {
  const name = ERROR_CODE_BY_NUMBER[number];
  return name === undefined ? 500 : ERROR_CODES[name].httpStatus;
}

export function exitCodeForErrorCode(number: number): number {
  const name = ERROR_CODE_BY_NUMBER[number];
  return name === undefined ? 5 : ERROR_CODES[name].exitCode;
}

export function apiErrorFromPayload(
  payload: ApiErrorPayload,
  httpStatus: number,
  cause?: unknown,
): FakeDreamApiError {
  return new FakeDreamApiError({
    code: payload.code,
    number: payload.number,
    message: payload.message,
    httpStatus,
    detail: payload.detail,
    exitCode: undefined,
    cause,
  });
}
