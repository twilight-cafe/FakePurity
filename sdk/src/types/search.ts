import type { JsonValue, PageMeta, PaginationParams } from './common';
export interface NumericSearchDimension { min?: number; max?: number; step?: number; log?: boolean; }
export interface ChoiceSearchDimension { choices: JsonValue[]; }
export type SearchDimension = NumericSearchDimension | ChoiceSearchDimension;
export type SearchSpace = Record<string, SearchDimension>;
export interface SearchOptions { t0?: number; tmin?: number; cooling?: number; chains?: number; reheat?: number; coupling?: number; radius_min?: number; radius_max?: number; }
export interface SearchTrial { trial: number; strategy: string; score: number | null; params: Record<string, JsonValue>; status: string; error: string | null; model_hash: string | null; duration_ms: number; }
export interface SearchTrialsPage extends PageMeta { workspace: string; has_database: boolean; job_id: string; count: number; trials: SearchTrial[]; }
export interface SearchTrialsOptions extends PaginationParams { jobId?: string; }
