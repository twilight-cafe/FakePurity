import { FakeDreamProtocolError } from '../errors';
import type {
  FakeDreamEvent,
  HeartbeatEvent,
  LogEvent,
  ProgressEvent,
  ReadyEvent,
  ResultEvent,
} from '../types/events';
import type { JsonObject } from '../types/common';
import { isRecord } from '../util/type-guards';

export function parseEventLine(line: string): FakeDreamEvent | undefined {
  const trimmed = line.replace(/\r$/, '').trim();
  if (trimmed.length === 0) return undefined;
  let value: unknown;
  try {
    value = JSON.parse(trimmed);
  } catch (error) {
    throw new FakeDreamProtocolError('event stream line is not valid JSON', {
      body: trimmed,
      cause: error,
    });
  }
  if (!isRecord(value)) {
    throw new FakeDreamProtocolError('event stream line must be a JSON object', {
      body: trimmed,
    });
  }
  const name = value.event;
  if (typeof name !== 'string') {
    throw new FakeDreamProtocolError('event stream line has no event name', {
      body: trimmed,
    });
  }
  switch (name) {
    case 'ready':
      return value as unknown as ReadyEvent;
    case 'progress':
      return value as unknown as ProgressEvent;
    case 'log':
      return value as unknown as LogEvent;
    case 'heartbeat':
      return value as unknown as HeartbeatEvent;
    case 'result':
      return value as unknown as ResultEvent;
    default:
      return { event: 'unknown', name, raw: value as JsonObject };
  }
}

export async function* readNdjson(response: Response): AsyncGenerator<FakeDreamEvent> {
  if (response.body === null) {
    throw new FakeDreamProtocolError('event stream has no response body', {
      status: response.status,
    });
  }
  const reader = response.body.getReader();
  const decoder = new TextDecoder();
  let buffer = '';
  try {
    while (true) {
      const { done, value } = await reader.read();
      if (done) break;
      buffer += decoder.decode(value, { stream: true });
      let index = buffer.indexOf('\n');
      while (index !== -1) {
        const line = buffer.slice(0, index);
        buffer = buffer.slice(index + 1);
        const event = parseEventLine(line);
        if (event !== undefined) yield event;
        index = buffer.indexOf('\n');
      }
    }
    buffer += decoder.decode();
    const trailing = parseEventLine(buffer);
    if (trailing !== undefined) yield trailing;
  } finally {
    try {
      await reader.cancel();
    } catch {
      // The stream may already be closed or aborted; nothing to release.
    }
    reader.releaseLock();
  }
}
