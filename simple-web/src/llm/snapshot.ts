/**
 * A deliberately small, desensitised view of one workspace.
 *
 * Before anything reaches the LLM the snapshot drops the workspace name,
 * description, absolute paths and file names.  Column names and the label
 * column name are kept as-is so a page configuration can refer to real
 * columns; datasets are replaced by stable `dataset_1` tokens.  A column whose
 * sampled values are few enough to describe safely also carries its distinct
 * value set, so a split-by-column plan can be mapped without guessing.
 */

import type {
  DatasetProbe,
  FakeDreamClient,
  HandoffPage,
  ModelRow,
  SearchTrial,
  SplitName,
  WorkspaceContext,
} from 'fakedream-sdk';
import type { SettingsDocument } from '../api/settings';

const SPLITS: SplitName[] = ['train', 'verify', 'test'];

export interface SanitizedColumn {
  field: string;
  kind: string;
  nulls_in_sample: number;
  minimum?: number;
  maximum?: number;
  mean?: number;
  distinct_in_sample?: number;
  distinct_values?: string[];
}

/** Value sets above this size are too close to raw rows to be useful. */
const DISTINCT_VALUE_LIMIT = 20;

export interface SanitizedSplit {
  split: SplitName;
  rows: number;
  sampled_rows: number;
  columns: SanitizedColumn[];
  label?: {
    field: string;
    cardinality: number;
    counts: number[];
  };
}

export interface SanitizedDataset {
  id: string;
  format: string;
  sampled_rows: number;
  columns: SanitizedColumn[];
}

export interface SanitizedModel {
  library: string;
  algorithm: string;
  params: Record<string, unknown>;
  labels_count: number;
  verify: Record<string, number> | null;
}

export interface SanitizedTrial {
  score: number | null;
  status: string;
  params: Record<string, unknown>;
  error: string;
}

export interface SanitizedProject {
  workspace: {
    stage: string;
    has_handoff: boolean;
    counts: Record<string, number>;
  };
  datasets: SanitizedDataset[];
  splits: SanitizedSplit[];
  preprocess: {
    source: string;
    label: string;
    steps: Array<{ type: string; name: string; params?: Record<string, unknown> }>;
  };
  models: SanitizedModel[];
  search: {
    strategy: string;
    trials: number;
    metric: string;
    recent: SanitizedTrial[];
  };
  inference: {
    count: number;
    latest_rows: number[];
  };
}

export interface ProjectSnapshot {
  project: SanitizedProject;
  anonymizer: Anonymizer;
}

const isRecord = (value: unknown): value is Record<string, unknown> =>
  typeof value === 'object' && value !== null && !Array.isArray(value);

const rounded = (value: number): number => Number(value.toPrecision(6));

/** Two-way token map; the reverse half never leaves this browser. */
export class Anonymizer {
  private readonly sourceToToken = new Map<string, string>();
  private readonly tokenToSource = new Map<string, string>();

  /** Column names are intentionally kept: scripts need real column references. */
  field(name: string): string {
    return name;
  }

  source(name: string): string {
    if (name.length === 0) {
      return name;
    }
    const existing = this.sourceToToken.get(name);
    if (existing !== undefined) {
      return existing;
    }
    const token = `dataset_${this.sourceToToken.size + 1}`;
    this.sourceToToken.set(name, token);
    this.tokenToSource.set(token, name);
    return token;
  }

  /** Replace dataset file names inside free text; column names stay readable. */
  text(value: string): string {
    let output = value;
    const names = [...this.sourceToToken.entries()]
      .filter(([name]) => name.length > 0)
      .sort((left, right) => right[0].length - left[0].length);
    for (const [name, token] of names) {
      const escaped = name.replace(/[.*+?^${}()|[\]\\]/g, '\\$&');
      // Do not rewrite a file name inside an unrelated identifier.
      output = output.replace(
        new RegExp(`(?<![A-Za-z0-9_])${escaped}(?![A-Za-z0-9_])`, 'g'),
        token,
      );
    }
    return output;
  }

  value(value: unknown): unknown {
    if (typeof value === 'string') {
      return this.text(value);
    }
    if (Array.isArray(value)) {
      return value.map((item) => this.value(item));
    }
    if (isRecord(value)) {
      // Parameter *keys* are algorithm names and must stay intact; only values
      // can contain a dataset column name.
      return Object.fromEntries(
        Object.entries(value).map(([key, item]) => [key, this.value(item)]),
      );
    }
    return value;
  }

  /** Map a dataset token back to the real file name before a config is applied. */
  resolve(value: unknown): unknown {
    if (typeof value === 'string') {
      const direct = this.tokenToSource.get(value);
      if (direct !== undefined) {
        return direct;
      }
      let output = value;
      for (const [token, name] of this.tokenToSource.entries()) {
        output = output.split(token).join(name);
      }
      return output;
    }
    if (Array.isArray(value)) {
      return value.map((item) => this.resolve(item));
    }
    if (isRecord(value)) {
      return Object.fromEntries(
        Object.entries(value).map(([key, item]) => [this.resolve(key), this.resolve(item)]),
      );
    }
    return value;
  }
}

function columnProfile(
  anonymizer: Anonymizer,
  name: string,
  kind: string,
  values: unknown[],
): SanitizedColumn {
  const present = values.filter((value) => value !== null && value !== undefined);
  const profile: SanitizedColumn = {
    field: anonymizer.field(name),
    kind,
    nulls_in_sample: values.length - present.length,
  };
  if (kind === 'numeric') {
    const numbers = present
      .map((value) => (typeof value === 'number' ? value : Number(value)))
      .filter((value) => Number.isFinite(value));
    if (numbers.length > 0) {
      profile.minimum = rounded(Math.min(...numbers));
      profile.maximum = rounded(Math.max(...numbers));
      profile.mean = rounded(numbers.reduce((total, value) => total + value, 0) / numbers.length);
    }
  }
  const distinct = [...new Set(present.map((value) => anonymizer.text(String(value))))].sort();
  profile.distinct_in_sample = distinct.length;
  if (distinct.length > 0 && distinct.length <= DISTINCT_VALUE_LIMIT) {
    profile.distinct_values = distinct;
  }
  return profile;
}

function profileHandoff(
  anonymizer: Anonymizer,
  page: HandoffPage,
  label: string,
): SanitizedSplit {
  const split: SanitizedSplit = {
    split: page.table,
    rows: page.total,
    sampled_rows: page.rows.length,
    columns: page.columns.slice(0, 120).map((column) =>
      columnProfile(
        anonymizer,
        column.name,
        column.kind,
        page.rows.map((row) => row[column.name]),
      ),
    ),
  };
  if (label.length > 0 && page.columns.some((column) => column.name === label)) {
    const counts = new Map<string, number>();
    for (const row of page.rows) {
      const key = row[label] === null || row[label] === undefined ? '（空）' : String(row[label]);
      counts.set(key, (counts.get(key) ?? 0) + 1);
    }
    split.label = {
      field: anonymizer.field(label),
      cardinality: counts.size,
      counts: [...counts.values()].sort((left, right) => right - left),
    };
  }
  return split;
}

function datasetProfile(anonymizer: Anonymizer, id: string, format: string, probe: DatasetProbe): SanitizedDataset {
  return {
    id,
    format,
    sampled_rows: probe.rows_sampled,
    columns: probe.columns.slice(0, 120).map((column) => {
      const profile: SanitizedColumn = {
        field: anonymizer.field(column.name),
        kind: column.kind,
        nulls_in_sample: column.nulls,
        distinct_in_sample: column.distinct.length,
      };
      if (!column.distinct_truncated && column.distinct.length > 0 &&
        column.distinct.length <= DISTINCT_VALUE_LIMIT) {
        profile.distinct_values = column.distinct.map((value) => anonymizer.text(value));
      }
      return profile;
    }),
  };
}

function metricsOf(model: ModelRow): Record<string, number> | null {
  const verify = model.metrics?.verify;
  if (!verify) {
    return null;
  }
  const values: Record<string, number> = {};
  for (const key of ['accuracy', 'balanced_accuracy', 'f1_macro', 'log_loss']) {
    const value = verify[key];
    if (typeof value === 'number' && Number.isFinite(value)) {
      values[key] = value;
    }
  }
  return Object.keys(values).length > 0 ? values : null;
}

function trialProfile(anonymizer: Anonymizer, trial: SearchTrial): SanitizedTrial {
  return {
    score: trial.score,
    status: trial.status,
    params: (anonymizer.value(trial.params) ?? {}) as Record<string, unknown>,
    error: trial.error === null ? '' : anonymizer.text(trial.error),
  };
}

function extensionOf(name: string): string {
  const index = name.lastIndexOf('.');
  return index >= 0 ? name.slice(index + 1).toLowerCase() : '';
}

/** Fetch the workspace and strip identifiers before the prompt is built. */
export async function buildProjectSnapshot(
  client: FakeDreamClient,
  workspace: string,
  context: WorkspaceContext | null,
  settings: SettingsDocument,
  focusSource = '',
): Promise<ProjectSnapshot> {
  const anonymizer = new Anonymizer();
  const sources = settings.preprocess.source;
  const datasets: SanitizedDataset[] = [];

  try {
    const listing = await client.workspaces.files(workspace, { target: 'data' });
    const files = listing.files
      .filter((file) => !file.bookkeeping)
      .map((file) => file.name.replace(/^data\//, ''));
    for (const file of files) {
      anonymizer.source(file);
    }
    const probeFiles = files.slice(0, 3);
    if (focusSource.length > 0 && files.includes(focusSource) && !probeFiles.includes(focusSource)) {
      // The page's selected file must be visible even when data/ has many files.
      probeFiles.push(focusSource);
    }
    for (const file of probeFiles) {
      try {
        const probe = await client.data.dataset(workspace, { name: file, rows: 100 });
        datasets.push(datasetProfile(anonymizer, anonymizer.source(file), extensionOf(file), probe));
      } catch {
        datasets.push({
          id: anonymizer.source(file),
          format: extensionOf(file),
          sampled_rows: 0,
          columns: [],
        });
      }
    }
  } catch {
    // A workspace without inventory still has hand-off and model information.
  }

  const splits = await Promise.all(
    SPLITS.map(async (split): Promise<SanitizedSplit> => {
      try {
        const page = await client.data.handoff(workspace, { table: split, limit: 200 });
        return profileHandoff(anonymizer, page, settings.preprocess.label);
      } catch {
        return { split, rows: 0, sampled_rows: 0, columns: [] };
      }
    }),
  );

  let models: SanitizedModel[] = [];
  try {
    const page = await client.models.list(workspace, { limit: 20 });
    models = (page.models as ModelRow[]).slice(0, 10).map((model) => ({
      library: model.library,
      algorithm: model.algorithm,
      params: (anonymizer.value(model.params) ?? {}) as Record<string, unknown>,
      labels_count: model.labels.length,
      verify: metricsOf(model),
    }));
  } catch {
    models = [];
  }

  let recent: SanitizedTrial[] = [];
  try {
    const page = await client.search.trials(workspace, { limit: 50 });
    recent = page.trials.slice(0, 10).map((trial) => trialProfile(anonymizer, trial));
  } catch {
    recent = [];
  }

  let inferenceCount = 0;
  let latestRows: number[] = [];
  try {
    const page = await client.inferences.list(workspace, { limit: 20 });
    inferenceCount = page.count;
    latestRows = page.inferences.slice(0, 8).map((row) => row.row_count);
  } catch {
    inferenceCount = 0;
    latestRows = [];
  }

  const steps = settings.preprocess.steps.map((step) =>
    step.kind === 'python'
      ? { type: 'python', name: 'custom_script' }
      : { type: step.type, name: step.name },
  );

  return {
    anonymizer,
    project: {
      workspace: {
        stage: context?.stage.name ?? '',
        has_handoff: context?.has_handoff ?? false,
        counts: {
          datasets: context?.counts.data ?? 0,
          models: context?.counts.models ?? 0,
          evaluations: context?.counts.evaluations ?? 0,
          inferences: context?.counts['infer/result'] ?? 0,
        },
      },
      datasets,
      splits,
      preprocess: {
        source: sources.length > 0 ? anonymizer.source(sources) : '',
        label: settings.preprocess.label.length > 0 ? anonymizer.field(settings.preprocess.label) : '',
        steps,
      },
      models,
      search: {
        strategy: settings.search.strategy,
        trials: settings.search.trials,
        metric: settings.search.metric,
        recent,
      },
      inference: {
        count: inferenceCount,
        latest_rows: latestRows,
      },
    },
  };
}
