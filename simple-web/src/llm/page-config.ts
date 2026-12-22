/**
 * Page-level configuration prompts.  The model receives the desensitised
 * project snapshot plus the catalogue and returns a complete configuration for
 * exactly one page; the caller validates it and overwrites only that page's
 * settings key.
 */

import type {
  AlgorithmCatalog,
  AlgorithmCatalogEntry,
  HyperSearchCatalog,
  LlmMessage,
  ParameterSpec,
  SearchSpace,
  StepCatalog,
} from 'fakedream-sdk';
import type { SanitizedProject } from './snapshot';
import {
  isRecord,
  parseJsonObject,
  validateParameterValues,
  validateSearchSpace,
} from './validation';

export interface TrainAlgorithmConfig {
  library: string;
  algorithm: string;
  params: Record<string, unknown>;
}

export interface TrainConfig {
  algorithms: TrainAlgorithmConfig[];
}

export interface ParsedTrainConfig {
  config: TrainConfig;
  reasoning: string;
  warnings: string[];
  rejected: string[];
  raw: string;
}

export interface SearchAlgorithmConfig {
  library: string;
  algorithm: string;
  space: SearchSpace;
  trials: number;
}

export interface SearchConfig {
  strategy: string;
  trials: number;
  metric: string;
  seed: number;
  time_limit_seconds: number;
  algorithms: SearchAlgorithmConfig[];
}

export interface ParsedSearchConfig {
  config: SearchConfig;
  reasoning: string;
  warnings: string[];
  rejected: string[];
  raw: string;
}

export interface CurrentTrain {
  library: string;
  algorithm: string;
  params: Record<string, unknown>;
}

export interface CurrentSearch {
  strategy: string;
  trials: number;
  metric: string;
  seed: number;
  time_limit_seconds: number;
  algorithms: Array<{
    library: string;
    algorithm: string;
    space: SearchSpace;
    trials: number;
  }>;
}

export interface PreprocessConfigStep {
  kind: 'builtin' | 'pandas';
  type: string;
  name: string;
  title: string;
  category: string;
  params: Record<string, unknown>;
  isSplit: boolean;
}

export interface PreprocessConfig {
  source: string;
  label: string;
  steps: PreprocessConfigStep[];
}

export interface ParsedPreprocessConfig {
  config: PreprocessConfig;
  reasoning: string;
  warnings: string[];
  rejected: string[];
  raw: string;
}

export interface CurrentPreprocess {
  source: string;
  label: string;
  steps: Array<{
    kind: string;
    type: string;
    name: string;
    isSplit: boolean;
  }>;
}

export interface PreprocessParseContext {
  current: CurrentPreprocess;
  resolve(value: unknown): unknown;
  dataFiles: string[];
  columnsBySource: Record<string, string[]>;
  /** Complete value sets for columns the snapshot described with few values. */
  valuesBySource?: Record<string, Record<string, string[]>>;
}

interface PreprocessCatalogItem {
  key: string;
  kind: 'builtin' | 'pandas';
  type: string;
  name: string;
  title: string;
  summary: string;
  category: string;
  subcategory?: string;
  params: ParameterSpec[];
}

function catalogByKey(catalog: AlgorithmCatalog): Map<string, AlgorithmCatalogEntry> {
  return new Map(
    catalog.combinations.map((entry) => [`${entry.library}/${entry.algorithm}`, entry]),
  );
}

function catalogDocument(catalog: AlgorithmCatalog): Array<Record<string, unknown>> {
  return catalog.combinations.map((entry) => ({
    library: entry.library,
    algorithm: entry.algorithm,
    summary: entry.summary,
    parameters: entry.params,
  }));
}

function warningsOf(document: Record<string, unknown>): string[] {
  if (!Array.isArray(document.warnings)) {
    return [];
  }
  return document.warnings.filter(
    (item): item is string => typeof item === 'string' && item.trim().length > 0,
  );
}

function reasoningOf(document: Record<string, unknown>): string {
  return typeof document.reasoning === 'string' ? document.reasoning.trim() : '';
}

function unwrapConfig(
  document: Record<string, unknown>,
  keys: string[],
): Record<string, unknown> {
  for (const key of keys) {
    if (isRecord(document[key])) {
      return document[key] as Record<string, unknown>;
    }
  }
  return document;
}

/** Accept the documented array and the occasional library/algorithm map. */
function algorithmItems(
  value: unknown,
  mode: 'train' | 'search',
): Array<Record<string, unknown>> {
  if (Array.isArray(value)) {
    return value.filter((item): item is Record<string, unknown> => isRecord(item));
  }
  if (!isRecord(value)) {
    return [];
  }
  const items: Array<Record<string, unknown>> = [];
  for (const [key, item] of Object.entries(value)) {
    const [library, algorithm] = key.split('/', 2);
    if (!library || !algorithm) {
      continue;
    }
    const body = isRecord(item) ? item : {};
    items.push(
      mode === 'train'
        ? {
            library,
            algorithm,
            params: isRecord(body.params) ? body.params : body,
          }
        : {
            library,
            algorithm,
            space: isRecord(body.space) ? body.space : body,
          },
    );
  }
  return items;
}

const TRAIN_PROMPT = `你是一名资深机器学习配置助手。根据脱敏后的项目数据、算法目录和当前训练配置，返回这个工作区的完整训练配置。
只输出一个 JSON 对象，必须能被 JSON.parse 直接解析：所有键和字符串使用双引号，数字不要加引号，algorithms 必须是数组；不要输出 Markdown、注释、尾随逗号或 JSON 之外的文字。结构：
{
  "algorithms": [
    {"library": "sklearn", "algorithm": "logistic_regression", "params": {"C": 0.5, "max_iter": 500, "tol": 0.0001}}
  ],
  "reasoning": "为什么选这些算法与参数，引用数据规模、类别分布、特征量级或历史指标",
  "warnings": []
}
规则：
- 上面示例中的值只是示意，请根据项目数据替换；params 必须是对象，不能是数组或字符串。
- library/algorithm 必须来自提供的算法目录，params 只能使用该算法声明的参数。
- 必填参数必须写出；可选参数可以省略，未写出的由后端使用默认值，不要编造参数或越界值。
- 选择 1 到 6 个互补的算法；数据量小、类别不平衡或特征量级差异大时要保守。
- 项目会提供真实列名与标签列名，但不会提供原始单元格值；训练参数通常不需要引用列名。
- 只返回训练配置，不要返回预处理、超参搜索或推理配置。`;

const SEARCH_PROMPT = `你是一名资深机器学习调参助手。根据脱敏后的项目数据、算法目录、当前搜索配置和搜索规则，返回这个工作区的完整超参搜索配置。
只输出一个 JSON 对象，必须能被 JSON.parse 直接解析：所有键和字符串使用双引号，数字不要加引号，algorithms 必须是数组；不要输出 Markdown、注释、尾随逗号或 JSON 之外的文字。结构：
{
  "strategy": "random",
  "trials": 20,
  "metric": "balanced_accuracy",
  "seed": 0,
  "time_limit_seconds": 0,
  "algorithms": [
    {"library": "sklearn", "algorithm": "logistic_regression", "trials": 20, "space": {"C": {"min": 0.01, "max": 10, "log": true}}}
  ],
  "reasoning": "为什么这样设置，引用数据规模、类别分布、特征量级或历史指标",
  "warnings": []
}
规则：
- 上面示例中的值只是示意，请根据项目数据替换；space 必须是对象，数值维度的 min/max 必须是数字。
- strategy 和 metric 必须来自提供的列表；每个算法必须有独立的 trials（1 到 1000 的整数），顶层 trials 是缺失时的默认值；seed 和 time_limit_seconds 是 0 或正整数。
- library/algorithm 必须来自算法目录；space 只能包含该算法可搜索的参数。
- 数值参数用 min/max（可选 step/log），枚举和布尔参数用非空 choices；区间要围绕合理经验值，不要铺满安全边界。
- 选择 1 到 4 个算法；数据量小就把区间收窄，不要只搜极端 class_weight。
- 项目会提供真实列名与标签列名，但不会提供原始单元格值；搜索空间通常不需要引用列名。
- 只返回搜索配置，不要返回预处理、训练或推理配置。`;

const PREPROCESS_PROMPT = `你是一名资深数据预处理助手。根据脱敏后的项目数据、可用的内置/pandas 流程目录和当前预处理配置，返回这个工作区的完整预处理配置。
只输出一个 JSON 对象，必须能被 JSON.parse 直接解析：所有键和字符串使用双引号，数字不要加引号，steps 必须是数组；不要输出 Markdown、注释、尾随逗号或 JSON 之外的文字。结构：
{
  "source": "dataset_1",
  "label": "label",
  "steps": [
    {"kind": "builtin", "type": "dropna", "params": {}},
    {"kind": "builtin", "type": "sort", "params": {"by": ["date"]}},
    {"kind": "builtin", "type": "split", "params": {"split": {"by": "random", "train": 0.7, "verify": 0.15, "test": 0.15}, "test": true}}
  ],
  "reasoning": "为什么这样安排，引用数据规模、缺失、类型和类别分布",
  "warnings": []
}
规则：
- 上面示例中的值只是示意，请根据项目数据替换；params 必须是对象，不能是数组或字符串。
- source 必须是 project.datasets 中的 dataset_n token（或沿用 current_preprocess.source）；label 必须是所选 source 数据集中真实存在的标签列名。
- 只能使用 available_steps 中列出的 kind/type；不要返回自定义 Python 脚本，Python 代码由用户自己维护。
- available_steps.params 是“参数名 → 约束”的映射（type/required/choices/min/max/desc）；返回的步骤 params 只写参数名和值，必填参数必须提供，不要复制 type/choices 等约束键。
- params 只能使用该步骤声明的参数，类型、choices、min/max 必须合法；列参数和 expression 等文本中的列名使用真实列名。
- steps 必须且只能包含一个 split 步骤，滑动窗口 window 必须在 split 之前；split 放在流程最后。
- split 的 train/verify/test 使用 0 到 1 的比例，总和不超过 1；只输出两份时必须设 test:false。
- split 优先使用 by=random，或 stratified/time/group 并给出真实列名作为 column。仅当目标列带有 distinct_values，且能把每个取值映射到 train/verify/test 时，才允许 by=column，并必须同时给出 column 和完整的 assign；没有 distinct_values 的列不要使用 by=column，也不要猜测取值。
- 按数据情况组合必要的清洗、类型转换、缺失值处理、编码、缩放、日期特征或特征选择，不要堆叠无关步骤。
- current_columns 是当前选中数据文件的列名列表（宽表可能截断，总数见 current_column_count）；沿用当前 source 时优先从其中选择；切换 source 时使用该 source 的 dataset columns。
- 数据特征包含真实列名、类型、缺失数、类别数，以及取值不超过 20 个的列的 distinct_values；已有交接库时还包含数值范围/均值。未列出的原始单元格值仍然不可见。
- 项目会提供真实列名、标签列名、列摘要和低基数取值集合；只返回预处理配置，不要返回训练、搜索或推理配置。`;

/** Prompt for replacing the whole training plan. */
export function buildTrainConfigMessages(
  project: SanitizedProject,
  catalog: AlgorithmCatalog,
  current: CurrentTrain[],
  instruction: string,
): LlmMessage[] {
  return [
    { role: 'system', content: TRAIN_PROMPT },
    {
      role: 'user',
      content: `脱敏项目与训练配置（JSON）：\n${JSON.stringify({
        project,
        available_algorithms: catalogDocument(catalog),
        current_train: current,
        instruction,
      })}`,
    },
  ];
}

/** Prompt for replacing the whole search plan. */
export function buildSearchConfigMessages(
  project: SanitizedProject,
  catalog: AlgorithmCatalog,
  searchCatalog: HyperSearchCatalog | null,
  current: CurrentSearch,
  instruction: string,
): LlmMessage[] {
  return [
    { role: 'system', content: SEARCH_PROMPT },
    {
      role: 'user',
      content: `脱敏项目与搜索配置（JSON）：\n${JSON.stringify({
        project,
        available_algorithms: catalogDocument(catalog),
        search_rules: {
          strategies: searchCatalog?.strategies ?? [],
          metrics: catalog.metrics,
          max_trials: 1000,
        },
        current_search: current,
        instruction,
      })}`,
    },
  ];
}

/** Validate a complete training plan; one invalid algorithm never kills the rest. */
export function parseTrainConfig(raw: string, catalog: AlgorithmCatalog): ParsedTrainConfig {
  const rejected: string[] = [];
  const warnings: string[] = [];
  const document = unwrapConfig(parseJsonObject(raw, ['algorithms']), [
    'config',
    'training',
    'train_config',
  ]);
  const source = algorithmItems(document.algorithms, 'train');
  const byKey = catalogByKey(catalog);
  const algorithms: TrainAlgorithmConfig[] = [];
  for (const item of source) {
    if (!isRecord(item) || typeof item.library !== 'string' || typeof item.algorithm !== 'string') {
      rejected.push('有一个算法条目缺少 library 或 algorithm');
      continue;
    }
    const entry = byKey.get(`${item.library}/${item.algorithm}`);
    if (entry === undefined) {
      rejected.push(`${item.library}/${item.algorithm}: 算法目录中没有这个组合`);
      continue;
    }
    const params = isRecord(item.params) ? item.params : {};
    const validated = validateParameterValues(params, entry.params);
    rejected.push(...validated.rejected.map((line) => `${entry.algorithm}.${line}`));
    for (const spec of entry.params) {
      if (spec.required === true && !(spec.name in validated.params)) {
        warnings.push(`${entry.algorithm}.${spec.name} 是必填参数，当前建议没有给出`);
      }
    }
    algorithms.push({
      library: entry.library,
      algorithm: entry.algorithm,
      params: validated.params,
    });
  }
  if (algorithms.length === 0) {
    throw new Error(
      rejected.length > 0
        ? `没有可用的训练配置：${rejected.join('；')}`
        : '大模型没有返回训练算法',
    );
  }
  if (algorithms.length > 8) {
    warnings.push(`大模型返回了 ${algorithms.length} 个算法，只保留前 8 个`);
    algorithms.splice(8);
  }
  return {
    config: { algorithms },
    reasoning: reasoningOf(document),
    warnings: [...warnings, ...warningsOf(document)],
    rejected,
    raw,
  };
}

function integerOf(value: unknown): number | null {
  if (typeof value === 'number') {
    return Number.isInteger(value) ? value : null;
  }
  if (typeof value === 'string' && value.trim().length > 0) {
    const parsed = Number(value);
    return Number.isInteger(parsed) ? parsed : null;
  }
  return null;
}

/** Validate a complete search plan; strategy/metric/trials are all-or-nothing. */
export function parseSearchConfig(
  raw: string,
  catalog: AlgorithmCatalog,
  searchCatalog: HyperSearchCatalog | null,
): ParsedSearchConfig {
  const document = unwrapConfig(
    parseJsonObject(raw, ['strategy', 'algorithms']),
    ['config', 'search', 'search_config'],
  );
  const strategies = searchCatalog?.strategies ?? [];
  const strategy =
    typeof document.strategy === 'string' ? document.strategy.trim().toLowerCase() : '';
  const metric = typeof document.metric === 'string' ? document.metric.trim().toLowerCase() : '';
  if (!strategies.includes(strategy)) {
    throw new Error(`strategy 不在允许的列表里：${strategies.join(', ')}`);
  }
  if (!catalog.metrics.includes(metric)) {
    throw new Error(`metric 不在允许的列表里：${catalog.metrics.join(', ')}`);
  }
  const trials =
    document.trials === undefined ? 10 : integerOf(document.trials);
  if (trials === null || trials < 1 || trials > 1000) {
    throw new Error('trials 必须是 1 到 1000 的整数');
  }
  const seed = document.seed === undefined ? 0 : integerOf(document.seed);
  if (seed === null || seed < 0) {
    throw new Error('seed 必须是 0 或正整数');
  }
  const timeLimit =
    document.time_limit_seconds === undefined ? 0 : integerOf(document.time_limit_seconds);
  if (timeLimit === null || timeLimit < 0) {
    throw new Error('time_limit_seconds 必须是 0 或正整数');
  }

  const source = algorithmItems(document.algorithms, 'search');
  const byKey = catalogByKey(catalog);
  const algorithms: SearchAlgorithmConfig[] = [];
  const rejected: string[] = [];
  const warnings: string[] = [];
  for (const item of source) {
    if (!isRecord(item) || typeof item.library !== 'string' || typeof item.algorithm !== 'string') {
      rejected.push('有一个算法条目缺少 library 或 algorithm');
      continue;
    }
    const entry = byKey.get(`${item.library}/${item.algorithm}`);
    if (entry === undefined) {
      rejected.push(`${item.library}/${item.algorithm}: 算法目录中没有这个组合`);
      continue;
    }
    const itemTrials =
      item.trials === undefined ? trials : integerOf(item.trials);
    if (itemTrials === null || itemTrials < 1 || itemTrials > 1000) {
      rejected.push(`${entry.library}/${entry.algorithm}: trials 必须是 1 到 1000 的整数`);
      continue;
    }
    const rawSpace = isRecord(item.space) ? item.space : {};
    const validated = validateSearchSpace(rawSpace, entry.params);
    rejected.push(...validated.rejected.map((line) => `${entry.algorithm}.${line}`));
    algorithms.push({
      library: entry.library,
      algorithm: entry.algorithm,
      space: validated.space,
      trials: itemTrials,
    });
  }
  if (algorithms.length === 0) {
    throw new Error(
      rejected.length > 0
        ? `没有可用的搜索配置：${rejected.join('；')}`
        : '大模型没有返回搜索算法',
    );
  }
  if (algorithms.length > 4) {
    warnings.push(`大模型返回了 ${algorithms.length} 个算法，只保留前 4 个`);
    algorithms.splice(4);
  }
  return {
    config: {
      strategy,
      trials,
      metric,
      seed,
      time_limit_seconds: timeLimit,
      algorithms,
    },
    reasoning: reasoningOf(document),
    warnings: [...warnings, ...warningsOf(document)],
    rejected,
    raw,
  };
}

function preprocessLibrary(catalog: StepCatalog): Map<string, PreprocessCatalogItem> {
  const merged = new Map<string, PreprocessCatalogItem>();
  for (const entry of catalog.steps ?? []) {
    if (entry.name === 'split' && entry.type !== 'split') {
      continue;
    }
    merged.set(`builtin:${entry.name}`, {
      key: `builtin:${entry.name}`,
      kind: 'builtin',
      type: entry.name,
      name: entry.name,
      title: String(entry.title ?? entry.name),
      summary: String(entry.summary ?? ''),
      category: String(entry.category ?? 'columns'),
      subcategory:
        entry.subcategory === undefined ? undefined : String(entry.subcategory),
      params: entry.params ?? [],
    });
  }
  for (const operation of catalog.pandas?.operations ?? []) {
    if (operation.builtin && merged.has(`builtin:${operation.builtin}`)) {
      continue;
    }
    merged.set(`pandas:${operation.name}`, {
      key: `pandas:${operation.name}`,
      kind: 'pandas',
      type: operation.name,
      name: operation.name,
      title: operation.title,
      summary: operation.summary,
      category: operation.category,
      params: operation.params ?? [],
    });
  }
  return merged;
}

function compactParameterSpec(spec: ParameterSpec): Record<string, unknown> {
  const compact: Record<string, unknown> = { type: spec.type };
  if (spec.required === true) {
    compact.required = true;
  }
  if (Array.isArray(spec.choices) && spec.choices.length > 0) {
    compact.choices = spec.choices;
  }
  if (spec.minimum !== undefined) {
    compact.min = spec.minimum;
  }
  if (spec.maximum !== undefined) {
    compact.max = spec.maximum;
  }
  // Text/list/JSON parameters carry semantics that names alone do not express
  // (for example date_cyclic.periods accepts named or numeric periods).
  const description = spec.description ?? '';
  if (
    (spec.type === 'string' || spec.type === 'string-list' || spec.type === 'json') &&
    description.length > 0
  ) {
    compact.desc = description.slice(0, 100);
  }
  return compact;
}

/**
 * Prompt-sized catalogue. Numeric bounds and choices stay compact; text-based
 * parameters keep a short description because their names alone are ambiguous.
 */
function preprocessCatalogDocument(catalog: StepCatalog): Array<Record<string, unknown>> {
  return [...preprocessLibrary(catalog).values()].map((item) => ({
    kind: item.kind,
    type: item.type,
    category: item.category,
    ...(item.subcategory === undefined ? {} : { subcategory: item.subcategory }),
    summary: item.summary.slice(0, 80),
    params: Object.fromEntries(
      item.params.map((spec) => [spec.name, compactParameterSpec(spec)]),
    ),
  }));
}

/** Prompt for replacing the whole preprocessing chain. */
export function buildPreprocessConfigMessages(
  project: SanitizedProject,
  catalog: StepCatalog,
  current: CurrentPreprocess,
  instruction: string,
  currentColumns: string[] = [],
): LlmMessage[] {
  const columnLimit = 500;
  return [
    { role: 'system', content: PREPROCESS_PROMPT },
    {
      role: 'user',
      content: `脱敏项目与预处理配置（JSON）：\n${JSON.stringify({
        project,
        available_steps: preprocessCatalogDocument(catalog),
        current_preprocess: current,
        current_columns: currentColumns.slice(0, columnLimit),
        current_column_count: currentColumns.length,
        instruction,
      })}`,
    },
  ];
}

function defaultPreprocessParams(specs: ParameterSpec[]): Record<string, unknown> {
  const values: Record<string, unknown> = {};
  for (const spec of specs) {
    if (spec.default !== undefined && spec.default !== null) {
      values[spec.name] = spec.default;
    } else if (spec.type === 'boolean') {
      values[spec.name] = false;
    } else if (spec.type === 'string-list') {
      values[spec.name] = [];
    }
  }
  return values;
}

function isEmptyParameter(value: unknown): boolean {
  if (value === undefined || value === null) {
    return true;
  }
  if (typeof value === 'string') {
    return value.trim().length === 0;
  }
  if (Array.isArray(value)) {
    return value.length === 0;
  }
  return false;
}

function resolvedString(value: unknown, resolve: (value: unknown) => unknown): string {
  const resolved = resolve(value);
  return typeof resolved === 'string' ? resolved.trim() : '';
}

function splitNumber(value: unknown): number | null {
  if (typeof value === 'number' && Number.isFinite(value)) {
    return value;
  }
  if (typeof value === 'string' && value.trim().length > 0) {
    const parsed = Number(value);
    return Number.isFinite(parsed) ? parsed : null;
  }
  return null;
}

const SPLIT_MODES = ['column', 'random', 'stratified', 'time', 'group'];
const SPLIT_SHARE_KEYS = ['train', 'verify', 'test'] as const;

function normaliseSplitParams(
  params: Record<string, unknown>,
  valuesByColumn?: Record<string, string[]>,
): Record<string, unknown> {
  const hasSplit = params.split !== undefined && params.split !== null;
  if (hasSplit && !isRecord(params.split)) {
    throw new Error('split 参数必须是对象');
  }
  const nested = isRecord(params.split);
  const document: Record<string, unknown> = nested
    ? (params.split as Record<string, unknown>)
    : params;
  const by = typeof document.by === 'string' ? document.by.trim() : 'random';
  if (!SPLIT_MODES.includes(by)) {
    throw new Error(`split.by 必须是 ${SPLIT_MODES.join(' / ')}`);
  }
  if (by === 'column') {
    const column = typeof document.column === 'string' ? document.column.trim() : '';
    if (column.length === 0) {
      throw new Error('split.by=column 需要 column');
    }
    const assign = document.assign;
    if (!isRecord(assign) || Object.keys(assign).length === 0) {
      throw new Error('split.by=column 需要 assign 把所有取值映射到 split 名称');
    }
    const mapping: Record<string, string> = {};
    for (const [value, target] of Object.entries(assign)) {
      const name = typeof target === 'string' ? target.trim() : '';
      if (!SPLIT_SHARE_KEYS.includes(name as (typeof SPLIT_SHARE_KEYS)[number])) {
        throw new Error(`split.assign['${value}'] 必须是 train / verify / test`);
      }
      mapping[value] = name;
    }
    const knownValues = valuesByColumn?.[column];
    if (knownValues === undefined || knownValues.length === 0) {
      throw new Error(`列 '${column}' 没有提供 distinct_values，不能用 by=column`);
    }
    const unknown = Object.keys(mapping).filter((value) => !knownValues.includes(value));
    const missing = knownValues.filter((value) => !(value in mapping));
    if (unknown.length > 0) {
      throw new Error(`split.assign 包含未知取值：${unknown.join('、')}`);
    }
    if (missing.length > 0) {
      throw new Error(`split.assign 缺少取值：${missing.join('、')}`);
    }
    const targets = new Set(Object.values(mapping));
    if (!targets.has('train') || !targets.has('verify')) {
      throw new Error('split.by=column 至少需要把一部分取值映射到 train 和 verify');
    }
    return {
      split: { by: 'column', column, assign: mapping },
      test: targets.has('test'),
    };
  }
  const split: Record<string, unknown> = { by };
  if (by !== 'random') {
    const column = typeof document.column === 'string' ? document.column.trim() : '';
    if (column.length === 0) {
      throw new Error(`split.by=${by} 需要 column`);
    }
    split.column = column;
  }
  for (const key of SPLIT_SHARE_KEYS) {
    if (document[key] === undefined || document[key] === null) {
      continue;
    }
    // The bare form uses `test: true|false` as the output flag, not a share.
    if (!nested && key === 'test' && typeof document.test === 'boolean') {
      continue;
    }
    const value = splitNumber(document[key]);
    if (value === null || value < 0 || value > 1) {
      throw new Error(`split.${key} 必须是 0 到 1 的比例`);
    }
    split[key] = value;
  }
  if (document.seed !== undefined) {
    const seed = splitNumber(document.seed);
    if (seed === null || seed < 0 || !Number.isInteger(seed)) {
      throw new Error('split.seed 必须是 0 或正整数');
    }
    split.seed = seed;
  }
  const explicitFlag =
    typeof params.test === 'boolean'
      ? params.test
      : typeof params.include_test === 'boolean'
        ? params.include_test
        : undefined;
  const numericTest = typeof split.test === 'number' ? split.test : undefined;
  let includeTest = explicitFlag ?? (numericTest === undefined || numericTest > 0);
  if (includeTest && numericTest === undefined) {
    const train = typeof split.train === 'number' ? split.train : 0.7;
    const verify = typeof split.verify === 'number' ? split.verify : 0.15;
    const remaining = 1 - train - verify;
    if (remaining > 0) {
      split.test = remaining;
    } else if (explicitFlag === true) {
      throw new Error('split.train + split.verify 已占满 1.0，无法再输出 test');
    } else {
      includeTest = false;
    }
  }
  if (!includeTest || (typeof split.test === 'number' && split.test <= 0)) {
    if (explicitFlag === true) {
      throw new Error('split.test 比例必须大于 0');
    }
    includeTest = false;
    delete split.test;
  }
  if (split.train === undefined) {
    split.train = 0.7;
  }
  if (split.verify === undefined) {
    split.verify = 0.15;
  }
  const total = (split.train as number) + (split.verify as number) +
    (typeof split.test === 'number' ? split.test : 0);
  if (total > 1.0000001) {
    throw new Error('split 的 train/verify/test 比例之和不能超过 1');
  }
  return { split, test: includeTest };
}

/** Validate a complete preprocessing chain; a bad step rejects the whole plan. */
export function parsePreprocessConfig(
  raw: string,
  catalog: StepCatalog,
  context: PreprocessParseContext,
): ParsedPreprocessConfig {
  const library = preprocessLibrary(catalog);
  const document = unwrapConfig(parseJsonObject(raw, ['steps']), [
    'config',
    'preprocess',
    'preprocess_config',
    'pipeline',
  ]);
  const warnings: string[] = [];
  const rejected: string[] = [];

  const rawSource = resolvedString(document.source, context.resolve);
  const source = rawSource.length > 0 ? rawSource : context.current.source;
  if (source.length === 0) {
    throw new Error('大模型没有给出数据文件，当前页也没有选择文件');
  }
  if (!context.dataFiles.includes(source)) {
    throw new Error(`source '${source}' 不在可选的数据文件中`);
  }
  if (rawSource.length === 0) {
    warnings.push('大模型没有给出数据文件，沿用当前选择');
  }

  const rawLabel = resolvedString(document.label, context.resolve);
  const label = rawLabel.length > 0 ? rawLabel : context.current.label;
  if (label.length === 0) {
    throw new Error('大模型没有给出标签列，当前页也没有选择标签');
  }
  if (rawLabel.length === 0) {
    warnings.push('大模型没有给出标签列，沿用当前选择');
  }
  const knownColumns = context.columnsBySource[source] ?? [];
  if (knownColumns.length > 0 && !knownColumns.includes(label)) {
    throw new Error(`label '${label}' 不是数据文件 ${source} 的列`);
  }
  if (context.current.steps.some((step) => step.kind === 'python')) {
    warnings.push('当前自定义 Python 步骤会被 AI 生成的流程替换');
  }

  const rawSteps = document.steps;
  if (!Array.isArray(rawSteps) || rawSteps.length === 0) {
    throw new Error('大模型没有返回预处理步骤');
  }
  if (rawSteps.length > 20) {
    throw new Error(`大模型返回了 ${rawSteps.length} 个步骤，最多允许 20 个`);
  }

  const steps: PreprocessConfigStep[] = [];
  for (const [index, rawStep] of rawSteps.entries()) {
    const position = `第 ${index + 1} 个步骤`;
    if (!isRecord(rawStep)) {
      rejected.push(`${position}不是 JSON 对象`);
      continue;
    }
    const nativeType = typeof rawStep.type === 'string' ? rawStep.type.trim() : '';
    const nativeName =
      typeof rawStep.op === 'string'
        ? rawStep.op.trim()
        : typeof rawStep.name === 'string'
          ? rawStep.name.trim()
          : '';
    const nativePandas = nativeType === 'pandas';
    const explicitKind = nativePandas
      ? 'pandas'
      : nativeType === 'builtin' || nativeType === 'split'
        ? 'builtin'
        : typeof rawStep.kind === 'string'
          ? rawStep.kind.trim().toLowerCase()
          : '';
    const rawType = nativePandas
      ? nativeName
      : nativeType === 'split'
        ? 'split'
        : nativeType === 'builtin'
          ? nativeName || nativeType
          : nativeType || nativeName;
    if (rawType.length === 0) {
      rejected.push(`${position}缺少 type`);
      continue;
    }
    if (explicitKind === 'python' || rawType === 'python') {
      rejected.push(`${position}: AI 不能生成自定义 Python 代码`);
      continue;
    }
    let item =
      explicitKind === 'builtin' || explicitKind === 'pandas'
        ? library.get(`${explicitKind}:${rawType}`)
        : undefined;
    item = item ?? library.get(`builtin:${rawType}`) ?? library.get(`pandas:${rawType}`);
    if (item === undefined) {
      rejected.push(`${position}: 流程 '${rawType}' 不在内置/pandas 目录中`);
      continue;
    }
    const entry = item;
    const rawParams = isRecord(rawStep.params) ? rawStep.params : {};
    const resolvedParams = context.resolve(rawParams);
    if (!isRecord(resolvedParams)) {
      rejected.push(`${position}: params 必须是对象`);
      continue;
    }

    let params: Record<string, unknown>;
    if (entry.type === 'split') {
      try {
        const normalised = normaliseSplitParams(
          resolvedParams,
          context.valuesBySource?.[source],
        );
        const splitDocument = normalised.split;
        if (
          isRecord(splitDocument) &&
          typeof splitDocument.column === 'string' &&
          knownColumns.length > 0 &&
          !knownColumns.includes(splitDocument.column)
        ) {
          throw new Error(`切分列 '${splitDocument.column}' 不是数据文件 ${source} 的列`);
        }
        params = normalised;
      } catch (failure) {
        rejected.push(
          `${position}: ${failure instanceof Error ? failure.message : String(failure)}`,
        );
        continue;
      }
    } else {
      const validated = validateParameterValues(resolvedParams, entry.params);
      rejected.push(...validated.rejected.map((line) => `${position} ${entry.name}.${line}`));
      params = { ...defaultPreprocessParams(entry.params), ...validated.params };
      const missing = entry.params
        .filter((spec) => spec.required === true && isEmptyParameter(params[spec.name]))
        .map((spec) => spec.name);
      if (missing.length > 0) {
        rejected.push(`${position} ${entry.name} 缺少必填参数：${missing.join('、')}`);
      }
    }

    steps.push({
      kind: entry.kind,
      type: entry.type,
      name: entry.name,
      title: entry.title,
      category: entry.category,
      params,
      isSplit: entry.type === 'split',
    });
  }

  if (rejected.length > 0) {
    throw new Error(`预处理配置没有应用：${rejected.join('；')}`);
  }
  const splitCount = steps.filter((step) => step.isSplit).length;
  if (splitCount !== 1) {
    throw new Error(`预处理流程必须且只能包含一个 split 步骤，当前有 ${splitCount} 个`);
  }
  const splitIndex = steps.findIndex((step) => step.isSplit);
  const windowIndex = steps.findIndex(
    (step) => step.kind === 'builtin' && step.type === 'window',
  );
  if (windowIndex >= 0 && windowIndex >= splitIndex) {
    throw new Error('滑动窗口 window 必须放在 split 之前');
  }

  return {
    config: { source, label, steps },
    reasoning: reasoningOf(document),
    warnings: [...warnings, ...warningsOf(document)],
    rejected: [],
    raw,
  };
}
