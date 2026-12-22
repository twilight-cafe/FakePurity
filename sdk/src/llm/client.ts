/**
 * OpenAI-compatible chat client used by the browser-side explainability page.
 *
 * The FakeDream host never sees the LLM configuration or the prompt.  This
 * module is the single wire implementation used by `simple-web`: it posts to
 * `<baseUrl>/chat/completions`, consumes server-sent events and returns the
 * assembled answer.  Providers that ignore `stream: true` and answer with one
 * JSON document are accepted as well.
 */

import type { FetchLike } from '../http/transport';

export interface LlmConfig {
  baseUrl: string;
  model: string;
  apiKey?: string;
  temperature?: number;
  maxTokens?: number;
  /**
   * `auto` omits the field.  OpenAI-compatible reasoning models accept
   * `reasoning_effort`; other providers usually ignore it.
   */
  reasoningEffort?: LlmReasoningEffort;
}

export type LlmReasoningEffort =
  | 'auto'
  | 'none'
  | 'minimal'
  | 'low'
  | 'medium'
  | 'high'
  | 'xhigh';

export interface LlmModelRequest {
  baseUrl: string;
  apiKey?: string;
}

export interface LlmModel {
  id: string;
  owned_by?: string;
}

export type LlmRole = 'system' | 'user' | 'assistant';

export interface LlmMessage {
  role: LlmRole;
  content: string;
}

export interface LlmCallbacks {
  onStatus?(message: string): void;
  onText?(delta: string): void;
}

export interface LlmOptions {
  fetch?: FetchLike;
  signal?: AbortSignal;
  callbacks?: LlmCallbacks;
}

export class LlmError extends Error {
  readonly status: number;
  readonly detail: string;

  constructor(message: string, status = 0, detail = '') {
    super(message);
    this.name = 'LlmError';
    this.status = status;
    this.detail = detail;
  }
}

/** Build the OpenAI-compatible endpoint from a user-supplied base URL. */
export function chatCompletionsEndpoint(baseUrl: string): string {
  const trimmed = baseUrl.trim();
  if (trimmed.length === 0) {
    throw new LlmError('a base URL is required');
  }
  const normalized = trimmed.replace(/\/+$/, '');
  return /\/chat\/completions$/i.test(normalized)
    ? normalized
    : `${normalized}/chat/completions`;
}

/** Build the model-list endpoint, accepting a base URL or a full chat URL. */
export function modelsEndpoint(baseUrl: string): string {
  const trimmed = baseUrl.trim();
  if (trimmed.length === 0) {
    throw new LlmError('a base URL is required');
  }
  let normalized = trimmed.replace(/\/+$/, '');
  if (/\/chat\/completions$/i.test(normalized)) {
    normalized = normalized.replace(/\/chat\/completions$/i, '');
  }
  return /\/models$/i.test(normalized) ? normalized : `${normalized}/models`;
}

function textFromContent(content: unknown): string {
  if (typeof content === 'string') {
    return content;
  }
  if (!Array.isArray(content)) {
    return '';
  }
  return content
    .map((part) => {
      if (typeof part !== 'object' || part === null) {
        return '';
      }
      const text = (part as { text?: unknown }).text;
      return typeof text === 'string' ? text : '';
    })
    .join('');
}

interface StreamParts {
  content: string;
  reasoning: string;
}

interface StreamEvent extends StreamParts {
  done: boolean;
}

const EMPTY_PARTS: StreamParts = { content: '', reasoning: '' };
const EMPTY_EVENT: StreamEvent = { content: '', reasoning: '', done: false };

function blockParts(block: unknown): StreamParts {
  if (typeof block !== 'object' || block === null) {
    return EMPTY_PARTS;
  }
  const record = block as Record<string, unknown>;
  const content = textFromContent(record.content);
  if (content.length > 0) {
    return { content, reasoning: '' };
  }
  // Some reasoning providers stream the whole answer as reasoning_content and
  // leave the final content empty when the output budget runs out.
  return {
    content: '',
    reasoning:
      textFromContent(record.reasoning_content) || textFromContent(record.reasoning),
  };
}

function partsOf(payload: string): StreamParts {
  let document: unknown;
  try {
    document = JSON.parse(payload);
  } catch {
    return EMPTY_PARTS;
  }
  if (typeof document !== 'object' || document === null) return EMPTY_PARTS;
  const choices = (document as { choices?: unknown }).choices;
  if (!Array.isArray(choices) || choices.length === 0) return EMPTY_PARTS;
  const first: unknown = choices[0];
  if (typeof first !== 'object' || first === null) return EMPTY_PARTS;
  for (const key of ['delta', 'message'] as const) {
    const parts = blockParts((first as Record<string, unknown>)[key]);
    if (parts.content.length > 0 || parts.reasoning.length > 0) return parts;
  }
  const text = (first as { text?: unknown }).text;
  return typeof text === 'string' ? { content: text, reasoning: '' } : EMPTY_PARTS;
}

/** Consume one SSE line and report content, reasoning and the terminal event. */
function eventOf(line: string): StreamEvent {
  const trimmed = line.trim();
  if (!trimmed.startsWith('data:')) return EMPTY_EVENT;
  const payload = trimmed.slice(5).trim();
  if (payload === '[DONE]') return { ...EMPTY_PARTS, done: true };
  return { ...partsOf(payload), done: false };
}

async function readResponse(response: Response, callbacks?: LlmCallbacks): Promise<string> {
  const reader = response.body?.getReader();
  if (reader === undefined) {
    throw new LlmError('the LLM response has no body');
  }
  const decoder = new TextDecoder();
  const parts: string[] = [];
  const reasoning: string[] = [];
  let raw = '';
  let buffer = '';
  let sawEvent = false;
  const append = (text: string) => {
    parts.push(text);
    callbacks?.onText?.(text);
  };
  const settled = () => {
    const answer = parts.join('');
    if (answer.length > 0) {
      return answer;
    }
    const fallback = reasoning.join('');
    if (fallback.length > 0) {
      callbacks?.onText?.(fallback);
    }
    return fallback;
  };
  const consume = (line: string) => {
    if (line.trim().startsWith('data:')) {
      sawEvent = true;
    }
    const event = eventOf(line);
    if (event.content.length > 0) {
      append(event.content);
    }
    if (event.reasoning.length > 0) {
      reasoning.push(event.reasoning);
    }
    return event.done;
  };
  for (;;) {
    const next = await reader.read();
    if (next.done) break;
    const chunk = decoder.decode(next.value, { stream: true });
    raw += chunk;
    buffer += chunk;
    const lines = buffer.split(/\r?\n/);
    buffer = lines.pop() ?? '';
    for (const line of lines) {
      if (consume(line)) return settled();
    }
  }
  const tail = decoder.decode();
  raw += tail;
  buffer += tail;
  if (buffer.length > 0 && consume(buffer)) {
    return settled();
  }
  if (sawEvent) {
    return settled();
  }
  // A provider may ignore `stream: true` and answer with one JSON document,
  // or omit the SSE content type while still emitting `data:` lines.  Looking
  // at the body, instead of trusting `content-type`, covers both cases.
  const parsed = partsOf(raw);
  if (parsed.content.length > 0) {
    append(parsed.content);
    return parsed.content;
  }
  if (parsed.reasoning.length > 0) {
    reasoning.push(parsed.reasoning);
    return settled();
  }
  // Some local servers emit one JSON object per line without the `data:` prefix.
  for (const line of raw.split(/\r?\n/)) {
    const piece = partsOf(line);
    if (piece.content.length > 0) {
      append(piece.content);
    } else if (piece.reasoning.length > 0) {
      reasoning.push(piece.reasoning);
    }
  }
  const answer = settled();
  return answer.length > 0 ? answer : raw;
}

function messageOf(error: unknown): string {
  return error instanceof Error ? error.message : String(error);
}

/**
 * Stream one chat completion and resolve to the assembled answer.
 *
 * `callbacks.onStatus` reports connection phases and `callbacks.onText` emits
 * every non-empty delta, so a caller can both show progress and render the
 * partial answer while it arrives.
 */
export async function chatCompletion(
  config: LlmConfig,
  messages: LlmMessage[],
  options: LlmOptions = {},
): Promise<string> {
  const endpoint = chatCompletionsEndpoint(config.baseUrl);
  const model = config.model.trim();
  if (model.length === 0) {
    throw new LlmError('a model name is required');
  }
  const fetchImpl = options.fetch ?? globalThis.fetch;
  if (typeof fetchImpl !== 'function') {
    throw new LlmError('fetch is not available');
  }
  const headers: Record<string, string> = {
    'Content-Type': 'application/json',
    Accept: 'text/event-stream',
  };
  if (config.apiKey && config.apiKey.length > 0) {
    headers.Authorization = `Bearer ${config.apiKey}`;
  }
  const body: Record<string, unknown> = { model, messages, stream: true };
  if (config.temperature !== undefined) body.temperature = config.temperature;
  if (config.maxTokens !== undefined) body.max_tokens = config.maxTokens;
  if (
    config.reasoningEffort !== undefined &&
    config.reasoningEffort !== 'auto'
  ) {
    body.reasoning_effort = config.reasoningEffort;
  }
  options.callbacks?.onStatus?.(`connecting ${endpoint}`);
  const started = Date.now();
  let response: Response;
  try {
    response = await fetchImpl(endpoint, {
      method: 'POST',
      headers,
      body: JSON.stringify(body),
      signal: options.signal,
    });
  } catch (error) {
    if (options.signal?.aborted) throw error;
    throw new LlmError('the LLM request failed', 0, messageOf(error));
  }
  if (!response.ok) {
    const detail = await response.text();
    throw new LlmError(`the LLM returned HTTP ${response.status}`, response.status, detail);
  }
  options.callbacks?.onStatus?.('streaming response');
  const text = await readResponse(response, options.callbacks);
  options.callbacks?.onStatus?.(`response complete in ${Date.now() - started} ms`);
  return text;
}

function modelItems(document: unknown): unknown[] {
  if (Array.isArray(document)) {
    return document;
  }
  if (typeof document !== 'object' || document === null) {
    return [];
  }
  const record = document as Record<string, unknown>;
  if (Array.isArray(record.data)) {
    return record.data;
  }
  return Array.isArray(record.models) ? record.models : [];
}

/**
 * Ask an OpenAI-compatible provider for its model ids.
 *
 * The console uses this to turn the model name into a dropdown.  A provider
 * without `/models` (or an unreachable one) rejects with `LlmError`, which is
 * the signal that the user may type a name instead.
 */
export async function listModels(
  config: LlmModelRequest,
  options: LlmOptions = {},
): Promise<LlmModel[]> {
  const endpoint = modelsEndpoint(config.baseUrl);
  const fetchImpl = options.fetch ?? globalThis.fetch;
  if (typeof fetchImpl !== 'function') {
    throw new LlmError('fetch is not available');
  }
  const headers: Record<string, string> = { Accept: 'application/json' };
  if (config.apiKey && config.apiKey.length > 0) {
    headers.Authorization = `Bearer ${config.apiKey}`;
  }
  options.callbacks?.onStatus?.(`connecting ${endpoint}`);
  let response: Response;
  try {
    response = await fetchImpl(endpoint, {
      method: 'GET',
      headers,
      signal: options.signal,
    });
  } catch (error) {
    if (options.signal?.aborted) throw error;
    throw new LlmError('the model list request failed', 0, messageOf(error));
  }
  if (!response.ok) {
    const detail = await response.text();
    throw new LlmError(`the model list returned HTTP ${response.status}`, response.status, detail);
  }
  const raw = await response.text();
  let document: unknown;
  try {
    document = JSON.parse(raw);
  } catch {
    throw new LlmError('the model list is not JSON', response.status, raw);
  }
  const models: LlmModel[] = [];
  for (const item of modelItems(document)) {
    if (typeof item !== 'object' || item === null) {
      continue;
    }
    const record = item as Record<string, unknown>;
    if (typeof record.id !== 'string' || record.id.trim().length === 0) {
      continue;
    }
    models.push({
      id: record.id,
      ...(typeof record.owned_by === 'string' ? { owned_by: record.owned_by } : {}),
    });
  }
  if (models.length === 0) {
    throw new LlmError('the model list is empty', response.status, raw);
  }
  options.callbacks?.onStatus?.(`model list complete (${models.length})`);
  return models;
}
