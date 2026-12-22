import { FakeDreamApiError } from 'fakedream-sdk';
import type { FakeDreamClient, SearchSpace, WorkspaceSettings } from 'fakedream-sdk';

export interface SearchAlgorithm {
  library: string;
  algorithm: string;
  space: SearchSpace;
  /** Per-algorithm search budget; falls back to the plan default when absent. */
  trials?: number;
}

export interface SearchSettings {
  enabled: boolean;
  algorithms: SearchAlgorithm[];
  strategy: string;
  trials: number;
  metric: string;
  time_limit_seconds: number;
  seed: number;
}

export interface PreprocessChainStep {
  kind: 'builtin' | 'pandas' | 'python';
  type: string;
  name: string;
  params: Record<string, unknown>;
  source?: string;
  isSplit: boolean;
  title: string;
  category: string;
}

export interface PreprocessSettings {
  source: string;
  label: string;
  steps: PreprocessChainStep[];
}

export interface TrainAlgorithmSettings {
  library: string;
  algorithm: string;
  params: Record<string, unknown>;
}

export interface TrainSettings {
  algorithms: TrainAlgorithmSettings[];
}

export interface SettingsDocument {
  version: number;
  search: SearchSettings;
  preprocess: PreprocessSettings;
  train: TrainSettings;
  [key: string]: unknown;
}

export const DEFAULT_SEARCH: SearchSettings = {
  enabled: false,
  algorithms: [],
  strategy: 'random',
  trials: 10,
  metric: 'balanced_accuracy',
  time_limit_seconds: 0,
  seed: 0,
};

export const DEFAULT_PREPROCESS: PreprocessSettings = {
  source: '',
  label: '',
  steps: [],
};

export const DEFAULT_TRAIN: TrainSettings = {
  algorithms: [],
};

const isRecord = (value: unknown): value is Record<string, unknown> =>
  typeof value === 'object' && value !== null && !Array.isArray(value);

const asNumber = (value: unknown, fallback: number): number =>
  typeof value === 'number' && Number.isFinite(value) ? value : fallback;

const asString = (value: unknown, fallback: string): string =>
  typeof value === 'string' && value.length > 0 ? value : fallback;

const asText = (value: unknown): string => (typeof value === 'string' ? value : '');

const asParams = (value: unknown): Record<string, unknown> =>
  isRecord(value) ? { ...value } : {};

function parseSearch(raw: unknown): SearchSettings {
  if (!isRecord(raw)) {
    return { ...DEFAULT_SEARCH, algorithms: [] };
  }
  const fallbackTrials = Math.max(
    1,
    Math.trunc(asNumber(raw.trials, DEFAULT_SEARCH.trials)),
  );
  const algorithms: SearchAlgorithm[] = [];
  if (Array.isArray(raw.algorithms)) {
    for (const entry of raw.algorithms) {
      if (!isRecord(entry) || typeof entry.library !== 'string' || typeof entry.algorithm !== 'string') {
        continue;
      }
      algorithms.push({
        library: entry.library,
        algorithm: entry.algorithm,
        space: isRecord(entry.space) ? (entry.space as SearchSpace) : {},
        trials: Math.max(1, Math.trunc(asNumber(entry.trials, fallbackTrials))),
      });
    }
  }
  return {
    enabled: raw.enabled === true,
    algorithms,
    strategy: asString(raw.strategy, DEFAULT_SEARCH.strategy),
    trials: fallbackTrials,
    metric: asString(raw.metric, DEFAULT_SEARCH.metric),
    time_limit_seconds: Math.max(0, Math.trunc(asNumber(raw.time_limit_seconds, 0))),
    seed: Math.max(0, Math.trunc(asNumber(raw.seed, 0))),
  };
}

function parsePreprocess(raw: unknown): PreprocessSettings {
  if (!isRecord(raw)) {
    return { ...DEFAULT_PREPROCESS, steps: [] };
  }
  const steps: PreprocessChainStep[] = [];
  if (Array.isArray(raw.steps)) {
    for (const entry of raw.steps) {
      if (!isRecord(entry)) {
        continue;
      }
      const kind =
        entry.kind === 'builtin' || entry.kind === 'pandas' || entry.kind === 'python'
          ? entry.kind
          : undefined;
      if (kind === undefined || typeof entry.type !== 'string' || entry.type.length === 0) {
        continue;
      }
      const name =
        typeof entry.name === 'string' && entry.name.length > 0 ? entry.name : entry.type;
      const step: PreprocessChainStep = {
        kind,
        type: entry.type,
        name,
        params: asParams(entry.params),
        isSplit: entry.isSplit === true,
        title: asString(entry.title, name),
        category: asString(entry.category, 'custom'),
      };
      if (kind === 'python' && typeof entry.source === 'string') {
        step.source = entry.source;
      }
      steps.push(step);
    }
  }
  return {
    source: asText(raw.source),
    label: asText(raw.label),
    steps,
  };
}

function parseTrain(raw: unknown): TrainSettings {
  const algorithms: TrainAlgorithmSettings[] = [];
  if (isRecord(raw) && Array.isArray(raw.algorithms)) {
    for (const entry of raw.algorithms) {
      if (
        !isRecord(entry) ||
        typeof entry.library !== 'string' ||
        entry.library.length === 0 ||
        typeof entry.algorithm !== 'string' ||
        entry.algorithm.length === 0
      ) {
        continue;
      }
      algorithms.push({
        library: entry.library,
        algorithm: entry.algorithm,
        params: asParams(entry.params),
      });
    }
  }
  return { algorithms };
}

/** The server stores this document verbatim; the console owns its shape. */
export function parseSettings(raw: unknown): SettingsDocument {
  const base: SettingsDocument = {
    version: 1,
    search: { ...DEFAULT_SEARCH, algorithms: [] },
    preprocess: { ...DEFAULT_PREPROCESS, steps: [] },
    train: { algorithms: [] },
  };
  if (!isRecord(raw)) {
    return base;
  }
  return {
    ...(raw as SettingsDocument),
    version: asNumber(raw.version, 1),
    search: parseSearch(raw.search),
    preprocess: parsePreprocess(raw.preprocess),
    train: parseTrain(raw.train),
  };
}

/**
 * Older Python hosts predate the `settings` command.  The console keeps
 * working by holding the document for the page session and says so in the modal
 * instead of failing to open a workspace at all.
 */
const sessionOnlyClients = new WeakSet<FakeDreamClient>();
const sessionDocuments = new Map<string, SettingsDocument>();

function isUnknownCommand(error: unknown): boolean {
  return (
    error instanceof FakeDreamApiError &&
    error.is('kInvalidArgument') &&
    /unknown command/i.test(error.message)
  );
}

export function isSessionOnlySettings(client: FakeDreamClient): boolean {
  return sessionOnlyClients.has(client);
}

export interface LoadedSettings {
  document: SettingsDocument;
  exists: boolean;
}

export async function loadSettings(client: FakeDreamClient, workspace: string): Promise<LoadedSettings> {
  if (sessionOnlyClients.has(client)) {
    const stored = sessionDocuments.get(workspace);
    return { document: stored ?? parseSettings(null), exists: stored !== undefined };
  }
  try {
    const result = await client.commands.settings({ workspace, action: 'get' });
    return { document: parseSettings(result.settings), exists: result.exists };
  } catch (error) {
    if (!isUnknownCommand(error)) {
      throw error;
    }
    sessionOnlyClients.add(client);
    return { document: parseSettings(null), exists: false };
  }
}

export async function saveSettings(
  client: FakeDreamClient,
  workspace: string,
  document: SettingsDocument,
): Promise<void> {
  if (sessionOnlyClients.has(client)) {
    sessionDocuments.set(workspace, document);
    return;
  }
  try {
    await client.commands.settings({
      workspace,
      action: 'set',
      document: document as unknown as WorkspaceSettings,
    });
  } catch (error) {
    if (!isUnknownCommand(error)) {
      throw error;
    }
    sessionOnlyClients.add(client);
    sessionDocuments.set(workspace, document);
  }
}
