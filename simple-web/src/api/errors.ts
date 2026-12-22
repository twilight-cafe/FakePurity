import {
  FakeDreamApiError,
  FakeDreamNetworkError,
  FakeDreamProtocolError,
  FakeDreamTimeoutError,
  FakeDreamValidationError,
} from 'fakedream-sdk';

/** One line, human readable, never a bare `[object Object]`. */
export function describeError(error: unknown): string {
  if (error instanceof FakeDreamApiError) {
    const detail = error.detail ? `（${error.detail}）` : '';
    return `${error.message}${detail} [${error.code}]`;
  }
  if (error instanceof FakeDreamValidationError) {
    return `参数不合法：${error.message}`;
  }
  if (error instanceof FakeDreamNetworkError) {
    return `网络错误：${error.message}`;
  }
  if (error instanceof FakeDreamProtocolError) {
    return `协议错误：${error.message}`;
  }
  if (error instanceof FakeDreamTimeoutError) {
    return `请求超时：${error.message}`;
  }
  if (error instanceof Error) {
    return error.message;
  }
  return String(error);
}

/** True when a 404 is the expected "nothing has been produced yet" answer. */
export function isNotFound(error: unknown): boolean {
  return error instanceof FakeDreamApiError && error.is('kNotFound');
}
