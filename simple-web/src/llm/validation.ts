/** Shared validation for anything an LLM proposes before it reaches a page. */

import type { ParameterSpec, SearchSpace } from 'fakedream-sdk';

export const isRecord = (value: unknown): value is Record<string, unknown> =>
  typeof value === 'object' && value !== null && !Array.isArray(value);

/** Accept fenced JSON or prose around a JSON object. */
export function extractJson(raw: string): string {
  const fenced = raw.match(/```(?:json)?\s*([\s\S]*?)```/i);
  const candidate = (fenced?.[1] ?? raw).trim();
  const start = candidate.indexOf('{');
  const end = candidate.lastIndexOf('}');
  return start >= 0 && end > start ? candidate.slice(start, end + 1) : candidate;
}

interface Span {
  start: number;
  end: number;
}

/**
 * Every balanced `{...}` span, including nested ones.  Reasoning text often
 * contains braces before the actual answer, so slicing from the first `{` to
 * the last `}` is not reliable.
 */
function balancedObjects(text: string): string[] {
  const starts: number[] = [];
  const spans: Span[] = [];
  let inString = false;
  let escaping = false;
  for (let index = 0; index < text.length; index += 1) {
    const char = text[index];
    if (inString) {
      if (escaping) {
        escaping = false;
      } else if (char === '\\') {
        escaping = true;
      } else if (char === '"') {
        inString = false;
      }
      continue;
    }
    if (char === '"') {
      inString = true;
    } else if (char === '{') {
      starts.push(index);
    } else if (char === '}') {
      const start = starts.pop();
      if (start !== undefined) {
        spans.push({ start, end: index + 1 });
      }
    }
  }
  // The last completed outer object is normally the answer; nested objects
  // and earlier examples follow it in this order.
  return spans
    .sort((left, right) => right.end - left.end || left.start - right.start)
    .map((span) => text.slice(span.start, span.end));
}

function hasPreferredKeys(record: Record<string, unknown>, keys: string[]): boolean {
  if (keys.some((key) => key in record)) {
    return true;
  }
  return Object.values(record).some(
    (value) => isRecord(value) && keys.some((key) => key in value),
  );
}

/** Parse the answer tolerantly: fences, prose, braces and trailing commas are common. */
export function parseJsonObject(
  raw: string,
  preferredKeys: string[] = [],
): Record<string, unknown> {
  const fenced = [...raw.matchAll(/```(?:json)?\s*([\s\S]*?)```/gi)]
    .map((match) => match[1].trim())
    .reverse();
  const candidates = [
    ...fenced,
    raw.trim(),
    ...balancedObjects(raw),
    extractJson(raw),
  ];
  const candidatesWithKeys: Array<Record<string, unknown>> = [];
  const seen = new Set<string>();
  for (const candidate of candidates) {
    if (candidate.length === 0 || seen.has(candidate)) {
      continue;
    }
    seen.add(candidate);
    const cleaned = [candidate, candidate.replace(/,\s*([}\]])/g, '$1')];
    for (const attempt of cleaned) {
      try {
        let parsed: unknown = JSON.parse(attempt);
        if (typeof parsed === 'string') {
          parsed = JSON.parse(parsed);
        }
        if (Array.isArray(parsed)) {
          const single = parsed.find(isRecord);
          if (
            parsed.length === 1 &&
            single !== undefined &&
            (preferredKeys.length === 0 || hasPreferredKeys(single, preferredKeys))
          ) {
            return single;
          }
          if (preferredKeys.includes('algorithms')) {
            return { algorithms: parsed };
          }
          if (preferredKeys.includes('steps')) {
            return { steps: parsed };
          }
          continue;
        }
        if (isRecord(parsed)) {
          if (preferredKeys.length === 0 || hasPreferredKeys(parsed, preferredKeys)) {
            return parsed;
          }
          candidatesWithKeys.push(parsed);
        }
      } catch {
        // Try the next candidate.
      }
    }
  }
  if (candidatesWithKeys.length > 0) {
    return candidatesWithKeys[0];
  }
  if (raw.trim().length === 0) {
    throw new Error(
      '大模型没有返回内容（空响应）。请提高输出上限、降低思维强度，或换用支持流式输出的模型后重试。',
    );
  }
  throw new Error(`大模型返回的 JSON 无法解析：${raw.trim().slice(0, 240)}`);
}

function numeric(value: unknown): number | null {
  if (typeof value === 'number' && Number.isFinite(value)) {
    return value;
  }
  if (typeof value === 'string' && value.trim().length > 0) {
    const parsed = Number(value);
    return Number.isFinite(parsed) ? parsed : null;
  }
  return null;
}

function booleanValue(value: unknown): boolean | null {
  if (typeof value === 'boolean') {
    return value;
  }
  if (value === 'true' || value === 'false') {
    return value === 'true';
  }
  return null;
}

interface Verdict {
  value: unknown;
  reason: string;
}

function withinRange(spec: ParameterSpec, value: number): string {
  if (spec.minimum !== undefined && value < spec.minimum) {
    return `小于最小值 ${spec.minimum}`;
  }
  if (spec.maximum !== undefined && value > spec.maximum) {
    return `大于最大值 ${spec.maximum}`;
  }
  return '';
}

function canonicalChoice(spec: ParameterSpec, value: unknown): unknown {
  const text = String(value);
  return spec.aliases?.[text] ?? value;
}

function validateValue(spec: ParameterSpec, value: unknown): Verdict {
  // List choices must be checked item by item in the string-list branch below;
  // comparing the whole array against scalar choices always fails for >1 item.
  if (spec.type !== 'string-list' && Array.isArray(spec.choices) && spec.choices.length > 0) {
    const candidate = canonicalChoice(spec, value);
    const match = spec.choices.find((choice) => String(choice) === String(candidate));
    return match === undefined
      ? { value: undefined, reason: `不在可选值 ${spec.choices.map(String).join(' / ')} 中` }
      : { value: match, reason: '' };
  }
  switch (spec.type) {
    case 'boolean': {
      const parsed = booleanValue(value);
      return parsed === null
        ? { value: undefined, reason: '需要 true 或 false' }
        : { value: parsed, reason: '' };
    }
    case 'integer':
    case 'number': {
      const parsed = numeric(value);
      if (parsed === null) {
        return { value: undefined, reason: '需要有限数字' };
      }
      if (spec.type === 'integer' && !Number.isInteger(parsed)) {
        return { value: undefined, reason: '需要整数' };
      }
      const range = withinRange(spec, parsed);
      return range.length === 0 ? { value: parsed, reason: '' } : { value: undefined, reason: range };
    }
    case 'string-list': {
      let items: string[];
      if (Array.isArray(value)) {
        items = value.map((item) => String(item));
      } else if (typeof value === 'string') {
        items = value.split(',').map((item) => item.trim()).filter(Boolean);
      } else {
        return { value: undefined, reason: '需要字符串数组' };
      }
      if (Array.isArray(spec.choices) && spec.choices.length > 0) {
        const allowed = spec.choices.map(String);
        const normalized = items.map((item) => String(canonicalChoice(spec, item)));
        const unknown = normalized.filter((item) => !allowed.includes(item));
        if (unknown.length > 0) {
          return {
            value: undefined,
            reason: `只能使用 ${allowed.join(' / ')}，收到 ${unknown.join(' / ')}`,
          };
        }
        return { value: normalized, reason: '' };
      }
      return { value: items, reason: '' };
    }
    case 'json':
      return typeof value === 'object' && value !== null
        ? { value, reason: '' }
        : { value: undefined, reason: '需要 JSON 对象或数组' };
    default:
      return typeof value === 'string' || typeof value === 'number' || typeof value === 'boolean'
        ? { value: String(value), reason: '' }
        : { value: undefined, reason: '需要字符串' };
  }
}

export interface ParameterValidation {
  params: Record<string, unknown>;
  rejected: string[];
}

/** Keep only declared parameters whose values match their spec. */
export function validateParameterValues(
  source: Record<string, unknown>,
  specs: ParameterSpec[],
): ParameterValidation {
  const byName = new Map(specs.map((spec) => [spec.name, spec]));
  const params: Record<string, unknown> = {};
  const rejected: string[] = [];
  for (const [name, value] of Object.entries(source)) {
    const spec = byName.get(name);
    if (spec === undefined) {
      rejected.push(`${name}: 参数表中没有这个参数`);
      continue;
    }
    const verdict = validateValue(spec, value);
    if (verdict.reason.length > 0) {
      rejected.push(`${name}: ${verdict.reason}`);
    } else {
      params[name] = verdict.value;
    }
  }
  return { params, rejected };
}

function searchableSpec(spec: ParameterSpec): boolean {
  if (Array.isArray(spec.choices) && spec.choices.length > 0) {
    return true;
  }
  return spec.type === 'boolean' || spec.type === 'integer' || spec.type === 'number';
}

function parseChoiceDimension(spec: ParameterSpec, value: unknown): Verdict {
  const candidate =
    typeof value === 'string' ? value.split(',').map((item) => item.trim()).filter(Boolean) : value;
  if (!Array.isArray(candidate) || candidate.length === 0) {
    return { value: undefined, reason: 'choices 需要非空数组' };
  }
  if (spec.type === 'boolean') {
    const booleans: boolean[] = [];
    for (const item of candidate) {
      const parsed = booleanValue(item);
      if (parsed === null) {
        return { value: undefined, reason: '布尔搜索的 choices 只能包含 true/false' };
      }
      booleans.push(parsed);
    }
    return { value: { choices: booleans }, reason: '' };
  }
  if (!Array.isArray(spec.choices) || spec.choices.length === 0) {
    return { value: undefined, reason: '该参数不是枚举或布尔参数，请用 min/max' };
  }
  const chosen: unknown[] = [];
  for (const item of candidate) {
    const match = spec.choices.find((choice) => String(choice) === String(item));
    if (match === undefined) {
      return { value: undefined, reason: `包含不属于可选值的项 ${String(item)}` };
    }
    chosen.push(match);
  }
  return { value: { choices: chosen }, reason: '' };
}

function parseNumericDimension(value: unknown): Verdict {
  const candidate = Array.isArray(value) ? { min: value[0], max: value[1] } : value;
  if (!isRecord(candidate)) {
    return { value: undefined, reason: '需要 {"min": number, "max": number}' };
  }
  if ('choices' in candidate) {
    return { value: undefined, reason: '数值参数请用 min/max，不要用 choices' };
  }
  const low = numeric(candidate.min ?? candidate.low);
  const high = numeric(candidate.max ?? candidate.high);
  if (low === null || high === null) {
    return { value: undefined, reason: 'min 和 max 都必须是有限数字' };
  }
  if (high < low) {
    return { value: undefined, reason: 'max 小于 min' };
  }
  const dimension: Record<string, unknown> = { min: low, max: high };
  if (candidate.step !== undefined) {
    const step = numeric(candidate.step);
    if (step === null || step <= 0) {
      return { value: undefined, reason: 'step 必须是正数' };
    }
    dimension.step = step;
  }
  if (candidate.log !== undefined) {
    const log = booleanValue(candidate.log);
    if (log === null) {
      return { value: undefined, reason: 'log 必须是 true 或 false' };
    }
    if (log && low <= 0) {
      return { value: undefined, reason: '对数搜索要求 min > 0' };
    }
    dimension.log = log;
  }
  return { value: dimension, reason: '' };
}

export interface SpaceValidation {
  space: SearchSpace;
  rejected: string[];
}

/** Keep only declared, searchable dimensions that match their spec. */
export function validateSearchSpace(
  source: Record<string, unknown>,
  specs: ParameterSpec[],
): SpaceValidation {
  const byName = new Map(specs.map((spec) => [spec.name, spec]));
  const space: SearchSpace = {};
  const rejected: string[] = [];
  for (const [name, value] of Object.entries(source)) {
    const spec = byName.get(name);
    if (spec === undefined) {
      rejected.push(`${name}: 参数表中没有这个参数`);
      continue;
    }
    if (!searchableSpec(spec)) {
      rejected.push(`${name}: 这个参数不能搜索`);
      continue;
    }
    const hasChoices = Array.isArray(spec.choices) && spec.choices.length > 0;
    const verdict =
      hasChoices || spec.type === 'boolean'
        ? parseChoiceDimension(spec, (value as Record<string, unknown>)?.choices)
        : parseNumericDimension(value);
    if (verdict.reason.length > 0) {
      rejected.push(`${name}: ${verdict.reason}`);
    } else {
      space[name] = verdict.value as SearchSpace[string];
    }
  }
  return { space, rejected };
}
