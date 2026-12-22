import { describe, expect, it } from 'vitest';
import { parseEventLine, readNdjson } from '../../src/events/ndjson';
import { FakeDreamProtocolError } from '../../src/errors';
import type { FakeDreamEvent } from '../../src/types/events';
import { ndjsonResponse, controlledResponse } from '../support/stream';

async function collect(response: Response): Promise<FakeDreamEvent[]> {
  const events: FakeDreamEvent[] = [];
  for await (const event of readNdjson(response)) events.push(event);
  return events;
}

describe('parseEventLine', () => {
  it('returns undefined for an empty line', () => {
    expect(parseEventLine('')).toBeUndefined();
    expect(''.length).toBe(0);
  });

  it('returns undefined for a whitespace-only line', () => {
    expect(parseEventLine('  \t ')).toBeUndefined();
    expect('  \t '.trim()).toBe('');
  });

  it('returns undefined for a bare carriage return', () => {
    expect(parseEventLine('\r')).toBeUndefined();
    expect('\r'.charCodeAt(0)).toBe(13);
  });

  it('parses a ready event', () => {
    expect(parseEventLine('{"event":"ready","protocol":"ndjson/1"}')).toEqual({
      event: 'ready',
      protocol: 'ndjson/1',
    });
  });

  it('parses a progress event', () => {
    expect(
      parseEventLine(
        '{"event":"progress","stage":"train","current":2,"total":5,"message":"fit"}',
      ),
    ).toEqual({
      event: 'progress',
      stage: 'train',
      current: 2,
      total: 5,
      message: 'fit',
    });
  });

  it('parses a log event', () => {
    expect(
      parseEventLine('{"event":"log","level":"info","message":"hello","fields":{"a":1}}'),
    ).toEqual({
      event: 'log',
      level: 'info',
      message: 'hello',
      fields: { a: 1 },
    });
  });

  it('parses a heartbeat event', () => {
    expect(parseEventLine('{"event":"heartbeat"}')).toEqual({ event: 'heartbeat' });
  });

  it('parses a result event with data', () => {
    expect(
      parseEventLine(
        '{"event":"result","command":"train","ok":true,"exit_code":0,"data":{"job_id":"j"}}',
      ),
    ).toEqual({
      event: 'result',
      command: 'train',
      ok: true,
      exit_code: 0,
      data: { job_id: 'j' },
    });
  });

  it('parses a result event with an error', () => {
    expect(
      parseEventLine(
        '{"event":"result","command":"train","ok":false,"exit_code":5,"error":{"code":"kTrainingFailed","number":2001,"message":"bad"}}',
      ),
    ).toMatchObject({
      event: 'result',
      ok: false,
      error: { code: 'kTrainingFailed', number: 2001 },
    });
  });

  it('wraps an unknown event name without losing its payload', () => {
    expect(parseEventLine('{"event":"custom","value":3}')).toEqual({
      event: 'unknown',
      name: 'custom',
      raw: { event: 'custom', value: 3 },
    });
  });

  it('strips a trailing carriage return before parsing', () => {
    expect(parseEventLine('{"event":"heartbeat"}\r')).toEqual({
      event: 'heartbeat',
    });
  });

  it('rejects invalid JSON', () => {
    const error = (() => {
      try {
        parseEventLine('{oops');
      } catch (value) {
        return value;
      }
    })();
    expect(error).toBeInstanceOf(FakeDreamProtocolError);
    expect((error as FakeDreamProtocolError).body).toBe('{oops');
    expect((error as FakeDreamProtocolError).cause).toBeInstanceOf(SyntaxError);
  });

  it('rejects a JSON array', () => {
    expect(() => parseEventLine('[]')).toThrow('must be a JSON object');
  });

  it('rejects JSON null', () => {
    expect(() => parseEventLine('null')).toThrow(FakeDreamProtocolError);
  });

  it('rejects JSON primitives', () => {
    expect(() => parseEventLine('1')).toThrow(FakeDreamProtocolError);
  });

  it('rejects an event without a name', () => {
    expect(() => parseEventLine('{"value":1}')).toThrow(
      'event stream line has no event name',
    );
  });

  it('rejects a non-string event name', () => {
    expect(() => parseEventLine('{"event":7}')).toThrow(
      'event stream line has no event name',
    );
  });
});

describe('readNdjson', () => {
  it('reads one event', async () => {
    expect(await collect(ndjsonResponse(['{"event":"heartbeat"}\n']))).toEqual([
      { event: 'heartbeat' },
    ]);
  });

  it('reads multiple events from one chunk', async () => {
    const events = await collect(
      ndjsonResponse([
        '{"event":"ready","protocol":"ndjson/1"}\n{"event":"heartbeat"}\n',
      ]),
    );
    expect(events).toHaveLength(2);
    expect(events[0]?.event).toBe('ready');
    expect(events[1]?.event).toBe('heartbeat');
  });

  it('reassembles an event split across chunks', async () => {
    const events = await collect(
      ndjsonResponse([
        '{"event":"prog',
        'ress","stage":"train","current":1,',
        '"total":2}\n',
      ]),
    );
    expect(events).toEqual([
      { event: 'progress', stage: 'train', current: 1, total: 2 },
    ]);
  });

  it('skips empty and whitespace-only lines', async () => {
    const events = await collect(
      ndjsonResponse(['\n', '  \n', '{"event":"heartbeat"}\n', '\n']),
    );
    expect(events).toEqual([{ event: 'heartbeat' }]);
  });

  it('handles CRLF line endings', async () => {
    const events = await collect(
      ndjsonResponse(['{"event":"heartbeat"}\r\n{"event":"heartbeat"}\r\n']),
    );
    expect(events).toHaveLength(2);
  });

  it('reads a final line without a trailing newline', async () => {
    const events = await collect(ndjsonResponse(['{"event":"heartbeat"}']));
    expect(events).toEqual([{ event: 'heartbeat' }]);
  });

  it('decodes UTF-8 characters split across byte chunks', async () => {
    const bytes = new TextEncoder().encode(
      '{"event":"log","level":"info","message":"数据完成"}\n',
    );
    const body = new ReadableStream<Uint8Array>({
      start(controller) {
        controller.enqueue(bytes.slice(0, 12));
        controller.enqueue(bytes.slice(12, 13));
        controller.enqueue(bytes.slice(13));
        controller.close();
      },
    });
    const events = await collect(new Response(body));
    expect(events).toEqual([
      { event: 'log', level: 'info', message: '数据完成' },
    ]);
  });

  it('returns no events for an empty stream', async () => {
    expect(await collect(ndjsonResponse([]))).toEqual([]);
  });

  it('rejects a response without a body', async () => {
    const response = new Response(null, { status: 204 });
    await expect(collect(response)).rejects.toMatchObject({
      name: 'FakeDreamProtocolError',
      status: 204,
    });
  });

  it('propagates a malformed line error', async () => {
    await expect(collect(ndjsonResponse(['{"event":"heartbeat"}\n{oops\n']))).rejects.toThrow(
      FakeDreamProtocolError,
    );
  });

  it('propagates a stream read error', async () => {
    const controlled = controlledResponse();
    const promise = collect(controlled.response);
    controlled.fail(new Error('reader failed'));
    await expect(promise).rejects.toThrow('reader failed');
  });

  it('cancels the reader when the consumer stops early', async () => {
    let cancelled = false;
    const body = new ReadableStream<Uint8Array>({
      start(controller) {
        controller.enqueue(
          new TextEncoder().encode('{"event":"heartbeat"}\n{"event":"heartbeat"}\n'),
        );
      },
      cancel() {
        cancelled = true;
      },
    });
    for await (const event of readNdjson(new Response(body))) {
      expect(event).toEqual({ event: 'heartbeat' });
      break;
    }
    await Promise.resolve();
    expect(cancelled).toBe(true);
  });

  it('ignores a cancellation error when the consumer stops early', async () => {
    const body = new ReadableStream<Uint8Array>({
      start(controller) {
        controller.enqueue(new TextEncoder().encode('{"event":"heartbeat"}\n'));
      },
      cancel() {
        throw new Error('cancel failed');
      },
    });
    await expect(
      (async () => {
        for await (const event of readNdjson(new Response(body))) {
          expect(event).toEqual({ event: 'heartbeat' });
          break;
        }
      })(),
    ).resolves.toBeUndefined();
  });
});
