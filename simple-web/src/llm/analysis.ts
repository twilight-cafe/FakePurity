/**
 * The project snapshot sent to the LLM and the structured answer it returns.
 *
 * The snapshot is deliberately small: enough rows, metrics and trial summaries
 * to reason about, never the raw dataset.
 */

import type {
  InferenceRow,
  LlmMessage,
  ModelRow,
  SearchTrial,
  SplitName,
} from 'fakedream-sdk';
import { parseJsonObject } from './validation';

export const EXPLAIN_BLOCKS = ['preprocess', 'models', 'search', 'inference'] as const;
export type ExplainBlock = (typeof EXPLAIN_BLOCKS)[number];

export const EXPLAIN_BLOCK_LABELS: Record<ExplainBlock, string> = {
  preprocess: '预处理与切分',
  models: '模型指标',
  search: '超参搜索',
  inference: '推理记录',
};

export interface SplitSummary {
  split: SplitName;
  rows: number;
  columns: string[];
  ok: boolean;
}

export interface ProjectData {
  workspace: {
    name: string;
    description: string;
    stage: string;
    updated_at: string;
    counts: Record<string, number>;
    has_handoff: boolean;
  };
  splits: SplitSummary[];
  models: ModelRow[];
  trials: SearchTrial[];
  inferences: InferenceRow[];
}

export type AnalysisSeverity = 'info' | 'warning' | 'critical';

export interface AnalysisSection {
  title: string;
  analysis: string;
  data: ExplainBlock[];
  severity: AnalysisSeverity;
}

export interface AnalysisResult {
  summary: string;
  sections: AnalysisSection[];
  recommendations: string[];
  raw: string;
}

const METRIC_KEYS = ['accuracy', 'balanced_accuracy', 'f1_macro', 'log_loss', 'mcc'] as const;

const SYSTEM_PROMPT = `你是一名资深机器学习审查员。根据提供的项目数据给出可执行的审查意见。
只输出一个 JSON 对象，不要 Markdown 代码围栏，也不要输出 JSON 之外的任何文字。结构：
{
  "summary": "一段总体结论",
  "sections": [
    {
      "title": "板块标题",
      "analysis": "该板块的分析，可包含换行和简单列表",
      "data": ["preprocess", "models", "search", "inference"],
      "severity": "warning"
    }
  ],
  "recommendations": ["可执行建议"]
}
规则：
- 板块由你根据数据决定，通常 2-6 个，按重要性排序。
- data 只能从 preprocess、models、search、inference 中选择，表示该分析要结合哪些数据板块展示；可以为空数组。这些键分别对应预处理与切分、模型指标、超参搜索、推理记录。
- 分析必须引用数据中真实存在的数字和名称，不要编造。
- severity 必须是 info、warning 或 critical 之一：info 正常，warning 需要关注，critical 存在明显问题。`;

function metricValues(model: ModelRow, split: SplitName): Record<string, number> | null {
  const metrics = model.metrics?.[split];
  if (!metrics) {
    return null;
  }
  const values: Record<string, number> = {};
  for (const key of METRIC_KEYS) {
    const value = metrics[key];
    if (typeof value === 'number' && Number.isFinite(value)) {
      values[key] = value;
    }
  }
  return values;
}

function modelSummary(model: ModelRow): Record<string, unknown> {
  return {
    library: model.library,
    algorithm: model.algorithm,
    is_best: model.is_best,
    committed: model.committed,
    labels: model.labels,
    params: model.params,
    train: metricValues(model, 'train'),
    verify: metricValues(model, 'verify'),
    test: metricValues(model, 'test'),
  };
}

function trialSummary(trial: SearchTrial): Record<string, unknown> {
  return {
    trial: trial.trial,
    strategy: trial.strategy,
    score: trial.score,
    status: trial.status,
    params: trial.params,
    error: trial.error,
  };
}

function inferenceSummary(row: InferenceRow): Record<string, unknown> {
  return {
    input: row.input_name,
    rows: row.row_count,
    models: row.model_hash,
    result: row.result_hash,
    created_at: row.created_at,
  };
}

/** Compact, deterministic JSON for the prompt. */
export function buildProjectDocument(data: ProjectData): Record<string, unknown> {
  const rankedModels = [...data.models]
    .sort(
      (left, right) =>
        (right.metrics?.verify?.balanced_accuracy ?? -1) -
        (left.metrics?.verify?.balanced_accuracy ?? -1),
    )
    .slice(0, 12);
  const scoredTrials = data.trials
    .filter((trial) => trial.score !== null)
    .sort((left, right) => (right.score ?? -1) - (left.score ?? -1));
  const bestTrial = scoredTrials[0];
  return {
    workspace: data.workspace,
    preprocess: {
      splits: data.splits.map((split) => ({
        split: split.split,
        rows: split.rows,
        column_count: split.columns.length,
        columns: split.columns.slice(0, 60),
      })),
    },
    models: {
      total: data.models.length,
      committed: data.models.filter((model) => model.committed).length,
      best_models: data.models
        .filter((model) => model.is_best)
        .map((model) => `${model.library}/${model.algorithm}`),
      top: rankedModels.map(modelSummary),
    },
    search: {
      trial_count: data.trials.length,
      strategies: [...new Set(data.trials.map((trial) => trial.strategy))],
      best: bestTrial === undefined ? null : trialSummary(bestTrial),
      top_trials: scoredTrials.slice(0, 8).map(trialSummary),
    },
    inference: {
      count: data.inferences.length,
      latest: data.inferences.slice(0, 8).map(inferenceSummary),
    },
  };
}

export function buildAnalysisMessages(data: ProjectData): LlmMessage[] {
  return [
    { role: 'system', content: SYSTEM_PROMPT },
    {
      role: 'user',
      content: `项目数据（JSON）：\n${JSON.stringify(buildProjectDocument(data))}`,
    },
  ];
}

const isRecord = (value: unknown): value is Record<string, unknown> =>
  typeof value === 'object' && value !== null && !Array.isArray(value);

function severityOf(value: unknown): AnalysisSeverity {
  const normalized = typeof value === 'string' ? value.trim().toLowerCase() : '';
  return normalized === 'warning' || normalized === 'critical' ? normalized : 'info';
}

function blocksOf(value: unknown): ExplainBlock[] {
  if (!Array.isArray(value)) {
    return [];
  }
  return [...new Set(value.filter((item): item is ExplainBlock =>
    EXPLAIN_BLOCKS.includes(item as ExplainBlock),
  ))];
}

function fallback(raw: string): AnalysisResult {
  const text = raw.trim();
  return {
    summary: '大模型返回了非结构化内容，下面原样展示并附上项目数据。',
    sections:
      text.length === 0
        ? []
        : [
            {
              title: '原始输出',
              analysis: text,
              data: [...EXPLAIN_BLOCKS],
              severity: 'info',
            },
          ],
    recommendations: [],
    raw,
  };
}

/** Accept fenced JSON, prose around JSON, or plain text. Never throws. */
export function parseAnalysis(raw: string): AnalysisResult {
  let document: Record<string, unknown>;
  try {
    document = parseJsonObject(raw, ['summary', 'sections']);
  } catch {
    return fallback(raw);
  }
  const summary =
    typeof document.summary === 'string' ? document.summary.trim() : '';
  const sections: AnalysisSection[] = [];
  if (Array.isArray(document.sections)) {
    for (const entry of document.sections) {
      if (!isRecord(entry) || typeof entry.title !== 'string') {
        continue;
      }
      const analysis = typeof entry.analysis === 'string' ? entry.analysis.trim() : '';
      if (analysis.length === 0) {
        continue;
      }
      sections.push({
        title: entry.title.trim() || '分析',
        analysis,
        data: blocksOf(entry.data),
        severity: severityOf(entry.severity),
      });
    }
  }
  const recommendations = Array.isArray(document.recommendations)
    ? document.recommendations.filter(
        (item): item is string => typeof item === 'string' && item.trim().length > 0,
      )
    : [];
  if (sections.length === 0 && summary.length === 0) {
    return fallback(raw);
  }
  if (sections.length === 0) {
    sections.push({
      title: '总体结论',
      analysis: summary,
      data: [...EXPLAIN_BLOCKS],
      severity: 'info',
    });
  }
  return {
    summary: summary.length > 0 ? summary : '大模型没有给出总体结论。',
    sections,
    recommendations,
    raw,
  };
}
