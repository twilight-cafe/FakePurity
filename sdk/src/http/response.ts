import { FakeDreamApiError, FakeDreamProtocolError } from '../errors';
import { isApiErrorPayload, isRecord } from '../util/type-guards';

export async function parseJsonResponse(response: Response): Promise<unknown> {
  const text = await response.text();
  if (response.status === 204) return undefined;
  if (text.trim().length === 0) {
    throw new FakeDreamProtocolError('response body is empty', {
      status: response.status,
      body: text,
    });
  }
  let document: unknown;
  try {
    document = JSON.parse(text);
  } catch (error) {
    throw new FakeDreamProtocolError('response body is not valid JSON', {
      status: response.status,
      body: text,
      cause: error,
    });
  }
  return parseEnvelope(document, response.status);
}

export function parseEnvelope(document: unknown, status: number): unknown {
  if (!isRecord(document)) {
    throw new FakeDreamProtocolError('response envelope must be a JSON object', {
      status,
    });
  }
  if (document.ok === false) {
    const payload = document.error;
    if (!isApiErrorPayload(payload)) {
      throw new FakeDreamProtocolError('response error envelope is malformed', { status });
    }
    const exitCode = typeof document.exit_code === 'number' ? document.exit_code : undefined;
    throw new FakeDreamApiError({
      code: payload.code,
      number: payload.number,
      message: payload.message,
      detail: payload.detail,
      httpStatus: status,
      exitCode,
    });
  }
  if (document.ok !== true) {
    throw new FakeDreamProtocolError("response envelope has no boolean 'ok'", { status });
  }
  if (status < 200 || status >= 300) {
    throw new FakeDreamProtocolError('non-2xx response carried a success envelope', {
      status,
    });
  }
  if (!('data' in document)) {
    throw new FakeDreamProtocolError("response envelope has no 'data'", { status });
  }
  return document.data;
}
