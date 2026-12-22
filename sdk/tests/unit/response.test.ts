import { describe, expect, it } from 'vitest';
import {
  FakeDreamApiError,
  FakeDreamProtocolError,
} from '../../src/errors';
import { parseEnvelope, parseJsonResponse } from '../../src/http/response';
import { jsonOk, jsonError, textResponse } from '../support/fetch-mock';

describe('parseJsonResponse', () => {
  it('returns data from a successful envelope', async () => {
    const result = await parseJsonResponse(jsonOk({ value: 1 }));
    expect(result).toEqual({ value: 1 });
  });

  it('returns undefined for a 204 response', async () => {
    const response = new Response(null, { status: 204 });
    expect(await parseJsonResponse(response)).toBeUndefined();
  });

  it('rejects an empty body with its status', async () => {
    const response = new Response('', { status: 200 });
    await expect(parseJsonResponse(response)).rejects.toMatchObject({
      name: 'FakeDreamProtocolError',
      status: 200,
      body: '',
    });
  });

  it('rejects a whitespace-only body', async () => {
    const response = new Response('  \n\t', { status: 500 });
    await expect(parseJsonResponse(response)).rejects.toThrow('response body is empty');
  });

  it('rejects invalid JSON and keeps the parse cause', async () => {
    const response = new Response('{oops', { status: 200 });
    const error = await parseJsonResponse(response).catch((value: unknown) => value);
    expect(error).toBeInstanceOf(FakeDreamProtocolError);
    expect((error as FakeDreamProtocolError).body).toBe('{oops');
    expect((error as FakeDreamProtocolError).cause).toBeInstanceOf(SyntaxError);
  });

  it('rejects a JSON array', async () => {
    const response = new Response('[]', { status: 200 });
    await expect(parseJsonResponse(response)).rejects.toThrow(
      'response envelope must be a JSON object',
    );
  });

  it('rejects JSON null', async () => {
    const response = new Response('null', { status: 200 });
    await expect(parseJsonResponse(response)).rejects.toThrow(FakeDreamProtocolError);
  });

  it('rejects a JSON primitive', async () => {
    const response = new Response('42', { status: 200 });
    await expect(parseJsonResponse(response)).rejects.toThrow(FakeDreamProtocolError);
  });

  it('rejects an envelope without ok', async () => {
    const response = new Response('{"data":{}}', { status: 200 });
    await expect(parseJsonResponse(response)).rejects.toThrow(
      "response envelope has no boolean 'ok'",
    );
  });

  it('rejects a successful envelope without data', async () => {
    const response = new Response('{"ok":true}', { status: 200 });
    await expect(parseJsonResponse(response)).rejects.toThrow(
      "response envelope has no 'data'",
    );
  });

  it('accepts null data when the key is present', async () => {
    const response = new Response('{"ok":true,"data":null}', { status: 200 });
    expect(await parseJsonResponse(response)).toBeNull();
  });

  it('turns a valid error envelope into an API error', async () => {
    const response = jsonError(
      {
        code: 'kNotFound',
        number: 1001,
        message: 'missing workspace',
        detail: 'create it first',
      },
      404,
      3,
    );
    const error = await parseJsonResponse(response).catch((value: unknown) => value);
    expect(error).toBeInstanceOf(FakeDreamApiError);
    expect((error as FakeDreamApiError).code).toBe('kNotFound');
    expect((error as FakeDreamApiError).number).toBe(1001);
    expect((error as FakeDreamApiError).httpStatus).toBe(404);
    expect((error as FakeDreamApiError).detail).toBe('create it first');
    expect((error as FakeDreamApiError).exitCode).toBe(3);
  });

  it('turns a 2xx response with ok false into an API error', async () => {
    const response = jsonError(
      { code: 'kInternal', number: 5000, message: 'odd success status' },
      200,
    );
    const error = await parseJsonResponse(response).catch((value: unknown) => value);
    expect(error).toBeInstanceOf(FakeDreamApiError);
    expect((error as FakeDreamApiError).httpStatus).toBe(200);
  });

  it('leaves exitCode undefined when the server omits it', async () => {
    const response = new Response(
      JSON.stringify({
        ok: false,
        error: { code: 'kInvalidArgument', number: 1000, message: 'bad' },
      }),
      { status: 400 },
    );
    const error = (await parseJsonResponse(response).catch(
      (value: unknown) => value,
    )) as FakeDreamApiError;
    expect(error.exitCode).toBeUndefined();
  });

  it('rejects an error envelope without an error object', async () => {
    const response = new Response('{"ok":false}', { status: 400 });
    await expect(parseJsonResponse(response)).rejects.toThrow(
      'response error envelope is malformed',
    );
  });

  it('rejects an error envelope with a missing code', async () => {
    const response = new Response(
      JSON.stringify({ ok: false, error: { number: 1000, message: 'bad' } }),
      { status: 400 },
    );
    await expect(parseJsonResponse(response)).rejects.toThrow(
      'response error envelope is malformed',
    );
  });

  it('rejects an error envelope with a non-numeric number', async () => {
    const response = new Response(
      JSON.stringify({
        ok: false,
        error: { code: 'kInvalidArgument', number: '1000', message: 'bad' },
      }),
      { status: 400 },
    );
    await expect(parseJsonResponse(response)).rejects.toThrow(FakeDreamProtocolError);
  });

  it('rejects an error envelope with a missing message', async () => {
    const response = new Response(
      JSON.stringify({ ok: false, error: { code: 'x', number: 1 } }),
      { status: 400 },
    );
    await expect(parseJsonResponse(response)).rejects.toThrow(FakeDreamProtocolError);
  });

  it('rejects an error envelope with a non-string detail', async () => {
    const response = new Response(
      JSON.stringify({
        ok: false,
        error: { code: 'x', number: 1, message: 'bad', detail: 7 },
      }),
      { status: 400 },
    );
    await expect(parseJsonResponse(response)).rejects.toThrow(FakeDreamProtocolError);
  });
});

describe('parseEnvelope', () => {
  it('returns primitive data when the envelope is valid', () => {
    expect(parseEnvelope({ ok: true, data: 'text' }, 201)).toBe('text');
  });

  it('rejects a success envelope on a non-2xx status', () => {
    expect(() => parseEnvelope({ ok: true, data: {} }, 500)).toThrow(
      'non-2xx response carried a success envelope',
    );
  });

  it('uses the supplied status on a protocol error', () => {
    try {
      parseEnvelope('bad', 502);
      throw new Error('should not reach');
    } catch (error) {
      expect(error).toBeInstanceOf(FakeDreamProtocolError);
      expect((error as FakeDreamProtocolError).status).toBe(502);
    }
  });

  it('uses the supplied status on an API error', () => {
    try {
      parseEnvelope(
        {
          ok: false,
          error: { code: 'kConflict', number: 1002, message: 'exists' },
          exit_code: 3,
        },
        409,
      );
      throw new Error('should not reach');
    } catch (error) {
      expect(error).toBeInstanceOf(FakeDreamApiError);
      expect((error as FakeDreamApiError).httpStatus).toBe(409);
      expect((error as FakeDreamApiError).exitCode).toBe(3);
    }
  });

  it('ignores a non-numeric exit_code', () => {
    try {
      parseEnvelope(
        {
          ok: false,
          error: { code: 'kConflict', number: 1002, message: 'exists' },
          exit_code: '3',
        },
        409,
      );
      throw new Error('should not reach');
    } catch (error) {
      expect((error as FakeDreamApiError).exitCode).toBeUndefined();
    }
  });

  it('reports the status on malformed JSON documents', () => {
    try {
      parseEnvelope(null, 500);
      throw new Error('should not reach');
    } catch (error) {
      expect((error as FakeDreamProtocolError).status).toBe(500);
    }
  });

  it('parses text responses through parseJsonResponse only when JSON is valid', async () => {
    const response = textResponse('ok');
    await expect(parseJsonResponse(response)).rejects.toThrow(FakeDreamProtocolError);
  });
});
