/** A browser-side log bus so the LLM stream appears in the live console. */

export type LlmLogLevel = 'info' | 'progress' | 'warning' | 'error' | 'result';

export interface LlmLogEntry {
  level: LlmLogLevel;
  message: string;
}

type Listener = (entry: LlmLogEntry) => void;

const listeners = new Set<Listener>();

export function emitLlmLog(level: LlmLogLevel, message: string): void {
  const entry: LlmLogEntry = { level, message };
  for (const listener of [...listeners]) {
    listener(entry);
  }
}

export function subscribeLlmLogs(listener: Listener): () => void {
  listeners.add(listener);
  return () => {
    listeners.delete(listener);
  };
}
