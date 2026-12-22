/**
 * Minimal handwritten response samples for the resource tests.
 *
 * These replace the former generated fixture arrays.  Each sample contains only
 * the fields the contract test actually asserts on; the point is the request
 * shape, not a copy of a server response.
 */
export const MODELS: any[] = Array.from({ length: 8 }, (_, index) => ({
  hash: `model-${index}`,
  algorithm: 'lightgbm/gbdt',
  created_at: '2026-01-01T00:00:00Z',
}));

export const EVALUATION: any[] = [
  { split: 'train', rows: 10 },
  { split: 'valid', rows: 5 },
  { split: 'test', rows: 5 },
  { split: 'holdout', rows: 2 },
];

export const JOBS: any[] = Array.from({ length: 4 }, (_, index) => ({
  job_id: `job-${index}`,
  operation: 'train',
}));

export const INFERENCES: any[] = Array.from({ length: 4 }, (_, index) => ({
  result_hash: `result-${index}`,
  rows: 2,
}));

export const HANDOFF: any[] = [
  { symbol: 'AAA', split: 'train' },
  { symbol: 'BBB', split: 'valid' },
  { symbol: 'CCC', split: 'test' },
  { symbol: 'DDD', split: 'train' },
];

export const DATASET: any[] = Array.from({ length: 4 }, (_, index) => ({
  name: `column-${index}`,
  kind: 'number',
  distinct: Array.from({ length: 50 }, (__, item) => `value-${item}`),
}));

export const HISTORY: any[] = [
  { split: 'train', rows: 10 },
  { split: 'valid', rows: 4 },
  { split: 'test', rows: 4 },
  { split: 'train', rows: 2 },
];

export const SEARCH: any[] = Array.from({ length: 4 }, (_, index) => ({
  trial: index,
  score: 1 - index / 10,
}));
