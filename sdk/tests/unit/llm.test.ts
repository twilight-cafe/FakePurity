import { afterEach, describe, expect, it, vi } from 'vitest';
import {
  LlmError,
  chatCompletion,
  chatCompletionsEndpoint,
  listModels,
  modelsEndpoint,
  type LlmConfig,
  type LlmMessage,
} from '../../src/llm/client';
import type { FetchLike } from '../../src/http/transport';

afterEach(() => {
  vi.unstubAllGlobals();
});

const CONFIG: LlmConfig = {
  baseUrl: 'http://127.0.0.1:11434/v1/',
  apiKey: 'secret',
  model: 'demo-model',
  temperature: 0.2,
  maxTokens: 256,
};

const MESSAGES: LlmMessage[] = [
  { role: 'system', content: 'be useful' },
  { role: 'user', content: 'analyze this' },
];

function streamResponse(chunks: string[], contentType = 'text/event-stream'): Response {
  const encoder = new TextEncoder();
  const body = new ReadableStream<Uint8Array>({
    start(controller) {
      for (const chunk of chunks) {
        controller.enqueue(encoder.encode(chunk));
      }
      controller.close();
    },
  });
  return new Response(body, { headers: { 'content-type': contentType } });
}

describe('chatCompletionsEndpoint', () => {
  it('appends the path to a base URL', () => {
    expect(chatCompletionsEndpoint(' http://127.0.0.1:11434/v1/ ')).toBe(
      'http://127.0.0.1:11434/v1/chat/completions',
    );
  });

  it('accepts a full endpoint unchanged', () => {
    expect(chatCompletionsEndpoint('https://api.example.test/v1/chat/completions')).toBe(
      'https://api.example.test/v1/chat/completions',
    );
  });

  it('rejects a blank base URL', () => {
    expect(() => chatCompletionsEndpoint('   ')).toThrow(LlmError);
  });
});

describe('chatCompletion', () => {
  it('streams server-sent events and reports deltas', async () => {
    let captured: { url: string; init?: RequestInit } | undefined;
    const statuses: string[] = [];
    const deltas: string[] = [];
    const fetchMock: FetchLike = async (input, init) => {
      captured = { url: String(input), init };
      return streamResponse([
        'data: {"cho',
        'ices":[{"delta":{"content":"你"}}]}\n\n',
        'data: {"choices":[{"delta":{"content":"好"}}]}\r\n',
        'data: {"choices":[{"text":"尾"}]}\n',
        'data: {"choices":[{"delta":{}}]}\n',
        'data: not-json\n',
        'data: 3\n',
        'data: {"choices":3}\n',
        'data: {"choices":[{"message":{"content":"落"}}]}\n',
        'data: [DONE]\n\n',
      ]);
    };

    const text = await chatCompletion(CONFIG, MESSAGES, {
      fetch: fetchMock,
      callbacks: {
        onStatus: (message) => statuses.push(message),
        onText: (delta) => deltas.push(delta),
      },
    });

    expect(text).toBe('你好尾落');
    expect(deltas).toEqual(['你', '好', '尾', '落']);
    expect(statuses[0]).toBe(
      'connecting http://127.0.0.1:11434/v1/chat/completions',
    );
    expect(statuses).toContain('streaming response');
    expect(statuses[statuses.length - 1]).toMatch(/^response complete in \d+ ms$/);
    expect(captured?.url).toBe('http://127.0.0.1:11434/v1/chat/completions');
    expect(captured?.init?.method).toBe('POST');
    const headers = captured?.init?.headers as Record<string, string>;
    expect(headers.Authorization).toBe('Bearer secret');
    expect(headers.Accept).toBe('text/event-stream');
    expect(JSON.parse(String(captured?.init?.body))).toEqual({
      model: 'demo-model',
      messages: MESSAGES,
      stream: true,
      temperature: 0.2,
      max_tokens: 256,
    });
  });

  it('flushes a final event without a trailing newline', async () => {
    const fetchMock: FetchLike = async () =>
      streamResponse(['data: {"choices":[{"delta":{"content":"末"}}]}']);
    await expect(chatCompletion(CONFIG, MESSAGES, { fetch: fetchMock })).resolves.toBe(
      '末',
    );
  });

  it('stops at a final DONE marker without a trailing newline', async () => {
    const fetchMock: FetchLike = async () =>
      streamResponse([
        'data: {"choices":[{"delta":{"content":"末"}}]}\n\n',
        'data: [DONE]',
      ]);
    await expect(chatCompletion(CONFIG, MESSAGES, { fetch: fetchMock })).resolves.toBe(
      '末',
    );
  });

  it('accepts a non-streaming JSON answer', async () => {
    const seen: string[] = [];
    const fetchMock: FetchLike = async () =>
      new Response(JSON.stringify({ choices: [{ message: { content: '完整' } }] }), {
        headers: { 'content-type': 'application/json' },
      });
    await expect(
      chatCompletion(CONFIG, MESSAGES, {
        fetch: fetchMock,
        callbacks: { onText: (delta) => seen.push(delta) },
      }),
    ).resolves.toBe('完整');
    expect(seen).toEqual(['完整']);
  });

  it('reads an SSE body even when the content type is not text/event-stream', async () => {
    const seen: string[] = [];
    const fetchMock: FetchLike = async () =>
      streamResponse(
        ['data: {"choices":[{"delta":{"content":"跨"}}]}\n\n', 'data: [DONE]\n\n'],
        'application/json',
      );
    await expect(
      chatCompletion(CONFIG, MESSAGES, {
        fetch: fetchMock,
        callbacks: { onText: (delta) => seen.push(delta) },
      }),
    ).resolves.toBe('跨');
    expect(seen).toEqual(['跨']);
  });

  it('reads newline-delimited chat objects without data prefixes', async () => {
    const fetchMock: FetchLike = async () =>
      new Response(
        '{"choices":[{"delta":{"content":"甲"}}]}\n' +
          '{"choices":[{"delta":{"content":"乙"}}]}\n',
        { headers: { 'content-type': 'application/x-ndjson' } },
      );
    await expect(chatCompletion(CONFIG, MESSAGES, { fetch: fetchMock })).resolves.toBe(
      '甲乙',
    );
  });

  it('joins text blocks in array content', async () => {
    const fetchMock: FetchLike = async () =>
      new Response(
        JSON.stringify({
          choices: [
            {
              message: {
                content: [
                  { type: 'text', text: '块一' },
                  'ignored',
                  { type: 'image' },
                  { type: 'text', text: '块二' },
                ],
              },
            },
          ],
        }),
        { headers: { 'content-type': 'application/json' } },
      );
    await expect(chatCompletion(CONFIG, MESSAGES, { fetch: fetchMock })).resolves.toBe(
      '块一块二',
    );
  });

  it('falls back to reasoning_content when the content stream is empty', async () => {
    const seen: string[] = [];
    const fetchMock: FetchLike = async () =>
      streamResponse([
        'data: {"choices":[{"delta":{"reasoning_content":"{\\"source\\":"}}]}\n\n',
        'data: {"choices":[{"delta":{"reasoning_content":"\\"dataset_1\\"}"}}]}\n\n',
        'data: [DONE]\n\n',
      ]);
    await expect(
      chatCompletion(CONFIG, MESSAGES, {
        fetch: fetchMock,
        callbacks: { onText: (delta) => seen.push(delta) },
      }),
    ).resolves.toBe('{"source":"dataset_1"}');
    expect(seen).toEqual(['{"source":"dataset_1"}']);
  });

  it('prefers real content when reasoning and content are both streamed', async () => {
    const seen: string[] = [];
    const fetchMock: FetchLike = async () =>
      streamResponse([
        'data: {"choices":[{"delta":{"reasoning_content":"思考"}}]}\n\n',
        'data: {"choices":[{"delta":{"content":"答案"}}]}\n\n',
        'data: [DONE]\n\n',
      ]);
    await expect(
      chatCompletion(CONFIG, MESSAGES, {
        fetch: fetchMock,
        callbacks: { onText: (delta) => seen.push(delta) },
      }),
    ).resolves.toBe('答案');
    expect(seen).toEqual(['答案']);
  });

  it('reads reasoning from a non-streaming JSON answer', async () => {
    const fetchMock: FetchLike = async () =>
      new Response(
        JSON.stringify({
          choices: [{ message: { content: '', reasoning: '{"steps":[]}' } }],
        }),
        { headers: { 'content-type': 'application/json' } },
      );
    await expect(chatCompletion(CONFIG, MESSAGES, { fetch: fetchMock })).resolves.toBe(
      '{"steps":[]}',
    );
  });

  it('returns newline-delimited reasoning when no content follows', async () => {
    const fetchMock: FetchLike = async () =>
      new Response(
        '{"choices":[{"delta":{"reasoning_content":"甲"}}]}\n' +
          '{"choices":[{"delta":{"reasoning_content":"乙"}}]}\n',
        { headers: { 'content-type': 'application/x-ndjson' } },
      );
    await expect(chatCompletion(CONFIG, MESSAGES, { fetch: fetchMock })).resolves.toBe(
      '甲乙',
    );
  });

  it('returns an unstructured body as-is', async () => {
    const fetchMock: FetchLike = async () =>
      new Response('plain answer', { headers: { 'content-type': 'text/plain' } });
    await expect(chatCompletion(CONFIG, MESSAGES, { fetch: fetchMock })).resolves.toBe(
      'plain answer',
    );
  });

  it('returns JSON without chat choices as text', async () => {
    const fetchMock: FetchLike = async () =>
      new Response('{"hello":"world"}', {
        headers: { 'content-type': 'application/json' },
      });
    await expect(chatCompletion(CONFIG, MESSAGES, { fetch: fetchMock })).resolves.toBe(
      '{"hello":"world"}',
    );
  });

  it('omits optional headers and body fields', async () => {
    let body: Record<string, unknown> = {};
    let headers: Record<string, string> = {};
    const fetchMock: FetchLike = async (_input, init) => {
      headers = init?.headers as Record<string, string>;
      body = JSON.parse(String(init?.body));
      return streamResponse(['data: [DONE]\n\n']);
    };
    await chatCompletion(
      { baseUrl: 'http://127.0.0.1:11434/v1', model: ' m ' },
      MESSAGES,
      { fetch: fetchMock },
    );
    expect(headers.Authorization).toBeUndefined();
    expect(body).toEqual({ model: 'm', messages: MESSAGES, stream: true });
  });

  it('forwards a non-auto reasoning effort', async () => {
    let body: Record<string, unknown> = {};
    const fetchMock: FetchLike = async (_input, init) => {
      body = JSON.parse(String(init?.body));
      return streamResponse(['data: [DONE]\n\n']);
    };
    await chatCompletion(
      { ...CONFIG, reasoningEffort: 'high' },
      MESSAGES,
      { fetch: fetchMock },
    );
    expect(body.reasoning_effort).toBe('high');
  });

  it('omits auto reasoning effort', async () => {
    let body: Record<string, unknown> = {};
    const fetchMock: FetchLike = async (_input, init) => {
      body = JSON.parse(String(init?.body));
      return streamResponse(['data: [DONE]\n\n']);
    };
    await chatCompletion(
      { ...CONFIG, reasoningEffort: 'auto' },
      MESSAGES,
      { fetch: fetchMock },
    );
    expect(body).not.toHaveProperty('reasoning_effort');
  });

  it('rejects a blank model name', async () => {
    await expect(
      chatCompletion({ baseUrl: 'http://x/v1', model: '  ' }, MESSAGES, {
        fetch: async () => streamResponse([]),
      }),
    ).rejects.toBeInstanceOf(LlmError);
  });

  it('reports a missing fetch implementation', async () => {
    vi.stubGlobal('fetch', undefined);
    await expect(chatCompletion(CONFIG, MESSAGES)).rejects.toMatchObject({
      message: 'fetch is not available',
      status: 0,
    });
  });

  it('wraps a network failure', async () => {
    const fetchMock: FetchLike = async () => {
      throw new Error('connection reset');
    };
    await expect(chatCompletion(CONFIG, MESSAGES, { fetch: fetchMock })).rejects.toMatchObject({
      message: 'the LLM request failed',
      status: 0,
      detail: 'connection reset',
    });
  });

  it('keeps a non-Error network failure readable', async () => {
    const fetchMock = (async () => {
      throw 'boom';
    }) as unknown as FetchLike;
    await expect(chatCompletion(CONFIG, MESSAGES, { fetch: fetchMock })).rejects.toMatchObject({
      detail: 'boom',
    });
  });

  it('does not wrap an abort', async () => {
    const controller = new AbortController();
    controller.abort();
    const reason = new Error('aborted by the caller');
    const fetchMock: FetchLike = async () => {
      throw reason;
    };
    await expect(
      chatCompletion(CONFIG, MESSAGES, { fetch: fetchMock, signal: controller.signal }),
    ).rejects.toBe(reason);
  });

  it('reports an HTTP error with its body', async () => {
    const fetchMock: FetchLike = async () =>
      new Response('bad key', { status: 401, statusText: 'Unauthorized' });
    await expect(chatCompletion(CONFIG, MESSAGES, { fetch: fetchMock })).rejects.toMatchObject({
      message: 'the LLM returned HTTP 401',
      status: 401,
      detail: 'bad key',
    });
  });

  it('rejects an event stream without a body', async () => {
    const fetchMock: FetchLike = async () =>
      new Response(null, { headers: { 'content-type': 'text/event-stream' } });
    await expect(chatCompletion(CONFIG, MESSAGES, { fetch: fetchMock })).rejects.toBeInstanceOf(
      LlmError,
    );
  });
});

describe('modelsEndpoint', () => {
  it('appends /models to a base URL', () => {
    expect(modelsEndpoint(' http://127.0.0.1:11434/v1/ ')).toBe(
      'http://127.0.0.1:11434/v1/models',
    );
  });

  it('keeps a full models URL unchanged', () => {
    expect(modelsEndpoint('https://api.example.test/v1/models')).toBe(
      'https://api.example.test/v1/models',
    );
  });

  it('derives the models URL from a full chat URL', () => {
    expect(modelsEndpoint('https://api.example.test/v1/chat/completions')).toBe(
      'https://api.example.test/v1/models',
    );
  });

  it('rejects a blank base URL', () => {
    expect(() => modelsEndpoint('   ')).toThrow(LlmError);
  });
});

describe('listModels', () => {
  it('lists providers models, filtering unusable entries', async () => {
    let captured: { url: string; init?: RequestInit } | undefined;
    const statuses: string[] = [];
    const fetchMock: FetchLike = async (input, init) => {
      captured = { url: String(input), init };
      return new Response(
        JSON.stringify({
          data: [
            { id: 'alpha', owned_by: 'provider' },
            { id: '  ' },
            { id: 3 },
            null,
          ],
        }),
        { headers: { 'content-type': 'application/json' } },
      );
    };
    const models = await listModels(
      { baseUrl: 'https://api.example.test/v1/chat/completions', apiKey: 'secret' },
      { fetch: fetchMock, callbacks: { onStatus: (line) => statuses.push(line) } },
    );
    expect(models).toEqual([{ id: 'alpha', owned_by: 'provider' }]);
    expect(captured?.url).toBe('https://api.example.test/v1/models');
    expect(captured?.init?.method).toBe('GET');
    expect((captured?.init?.headers as Record<string, string>).Authorization).toBe(
      'Bearer secret',
    );
    expect(statuses[0]).toBe('connecting https://api.example.test/v1/models');
    expect(statuses[1]).toBe('model list complete (1)');
  });

  it('accepts a bare array without an API key', async () => {
    const fetchMock: FetchLike = async (_input, init) => {
      expect((init?.headers as Record<string, string>).Authorization).toBeUndefined();
      return new Response(JSON.stringify([{ id: 'local-model' }]), {
        headers: { 'content-type': 'application/json' },
      });
    };
    await expect(
      listModels({ baseUrl: 'http://127.0.0.1:1234/v1' }, { fetch: fetchMock }),
    ).resolves.toEqual([{ id: 'local-model' }]);
  });

  it('accepts a models envelope', async () => {
    const fetchMock: FetchLike = async () =>
      new Response(JSON.stringify({ models: [{ id: 'wrapped' }] }), {
        headers: { 'content-type': 'application/json' },
      });
    await expect(
      listModels({ baseUrl: 'http://x/v1' }, { fetch: fetchMock }),
    ).resolves.toEqual([{ id: 'wrapped' }]);
  });

  it('rejects an empty or shapeless list', async () => {
    for (const body of [
      '{"data":[]}',
      '{"hello":"world"}',
      '{"data":[{"id":""}]}',
      'null',
      '3',
    ]) {
      const fetchMock: FetchLike = async () =>
        new Response(body, { headers: { 'content-type': 'application/json' } });
      await expect(
        listModels({ baseUrl: 'http://x/v1' }, { fetch: fetchMock }),
      ).rejects.toMatchObject({ message: 'the model list is empty' });
    }
  });

  it('reports a non-JSON body', async () => {
    const fetchMock: FetchLike = async () =>
      new Response('not json', { headers: { 'content-type': 'text/plain' } });
    await expect(
      listModels({ baseUrl: 'http://x/v1' }, { fetch: fetchMock }),
    ).rejects.toMatchObject({ message: 'the model list is not JSON', detail: 'not json' });
  });

  it('reports an HTTP error with its body', async () => {
    const fetchMock: FetchLike = async () => new Response('forbidden', { status: 403 });
    await expect(
      listModels({ baseUrl: 'http://x/v1' }, { fetch: fetchMock }),
    ).rejects.toMatchObject({
      message: 'the model list returned HTTP 403',
      status: 403,
      detail: 'forbidden',
    });
  });

  it('reports a missing fetch implementation', async () => {
    vi.stubGlobal('fetch', undefined);
    await expect(listModels({ baseUrl: 'http://x/v1' })).rejects.toMatchObject({
      message: 'fetch is not available',
    });
  });

  it('wraps a network failure', async () => {
    const fetchMock: FetchLike = async () => {
      throw new Error('connection reset');
    };
    await expect(
      listModels({ baseUrl: 'http://x/v1' }, { fetch: fetchMock }),
    ).rejects.toMatchObject({
      message: 'the model list request failed',
      detail: 'connection reset',
    });
  });

  it('does not wrap an abort', async () => {
    const controller = new AbortController();
    controller.abort();
    const reason = new Error('aborted by the caller');
    const fetchMock: FetchLike = async () => {
      throw reason;
    };
    await expect(
      listModels({ baseUrl: 'http://x/v1' }, { fetch: fetchMock, signal: controller.signal }),
    ).rejects.toBe(reason);
  });
});
