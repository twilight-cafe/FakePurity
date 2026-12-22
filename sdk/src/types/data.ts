import type { JsonObject, PageMeta, PaginationParams } from './common';
import type { SplitName } from './models';
export interface HandoffColumn { name: string; kind: string; }
export interface HandoffPage extends PageMeta { workspace: string; has_handoff: boolean; source_job: string; label: string; tables: SplitName[]; table: SplitName; columns: HandoffColumn[]; total: number; rows: JsonObject[]; }
export interface HandoffOptions extends PaginationParams { table?: SplitName; }
export interface DatasetColumn { name: string; kind: string; distinct: string[]; distinct_truncated: boolean; nulls: number; }
export interface DatasetProbe { workspace: string; name: string; rows_sampled: number; rows_requested: number; columns: DatasetColumn[]; }
export interface DatasetOptions { name: string; rows?: number; }
export interface HistoryItem extends JsonObject { split: SplitName; }
export interface HistoryPage extends PageMeta { items: HistoryItem[]; total: number; start_date: string; end_date: string; date_field: string; label_field: string; }
export interface HistoryOptions extends PaginationParams { workspace: string; startDate?: string; endDate?: string; }
