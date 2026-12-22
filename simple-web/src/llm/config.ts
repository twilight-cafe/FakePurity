/** Browser-only LLM settings.  Nothing here ever reaches the Python host. */

import type { LlmReasoningEffort } from 'fakedream-sdk';

export interface LlmSettings {
  baseUrl: string;
  apiKey: string;
  model: string;
  temperature: number;
  maxTokens: number | null;
  reasoningEffort: LlmReasoningEffort;
}

export const REASONING_EFFORTS: LlmReasoningEffort[] = [
  'auto',
  'none',
  'minimal',
  'low',
  'medium',
  'high',
  'xhigh',
];

export const LLM_SETTINGS_EVENT = 'fakedream:llm-settings';

export const DEFAULT_LLM_SETTINGS: LlmSettings = {
  baseUrl: 'http://127.0.0.1:11434/v1',
  apiKey: '',
  model: '',
  temperature: 0.2,
  maxTokens: 4096,
  reasoningEffort: 'auto',
};

const STORAGE_KEY = 'fakedream.llm-settings.v1';

const isRecord = (value: unknown): value is Record<string, unknown> =>
  typeof value === 'object' && value !== null && !Array.isArray(value);

const asText = (value: unknown, fallback: string): string =>
  typeof value === 'string' ? value : fallback;

function asReasoningEffort(value: unknown): LlmReasoningEffort {
  return typeof value === 'string' && REASONING_EFFORTS.includes(value as LlmReasoningEffort)
    ? (value as LlmReasoningEffort)
    : DEFAULT_LLM_SETTINGS.reasoningEffort;
}

/** Read the browser copy; a damaged document falls back to the defaults. */
export function loadLlmSettings(): LlmSettings {
  if (typeof window === 'undefined') {
    return { ...DEFAULT_LLM_SETTINGS };
  }
  try {
    const raw = window.localStorage.getItem(STORAGE_KEY);
    if (raw === null) {
      return { ...DEFAULT_LLM_SETTINGS };
    }
    const parsed: unknown = JSON.parse(raw);
    if (!isRecord(parsed)) {
      return { ...DEFAULT_LLM_SETTINGS };
    }
    const temperature =
      typeof parsed.temperature === 'number' && Number.isFinite(parsed.temperature)
        ? Math.min(2, Math.max(0, parsed.temperature))
        : DEFAULT_LLM_SETTINGS.temperature;
    const maxTokens =
      typeof parsed.maxTokens === 'number' &&
      Number.isFinite(parsed.maxTokens) &&
      parsed.maxTokens > 0
        ? Math.trunc(parsed.maxTokens)
        : null;
    return {
      baseUrl: asText(parsed.baseUrl, DEFAULT_LLM_SETTINGS.baseUrl),
      apiKey: asText(parsed.apiKey, ''),
      model: asText(parsed.model, ''),
      temperature,
      maxTokens,
      reasoningEffort: asReasoningEffort(parsed.reasoningEffort),
    };
  } catch {
    return { ...DEFAULT_LLM_SETTINGS };
  }
}

export function saveLlmSettings(settings: LlmSettings): void {
  if (typeof window === 'undefined') {
    return;
  }
  window.localStorage.setItem(STORAGE_KEY, JSON.stringify(settings));
  window.dispatchEvent(new Event(LLM_SETTINGS_EVENT));
}

export function isLlmConfigured(settings: LlmSettings): boolean {
  return settings.baseUrl.trim().length > 0 && settings.model.trim().length > 0;
}
