import type { JsonObject, PageMeta, PaginationParams } from './common';
import type { JOB_STATUSES } from '../constants';
export type JobStatus = (typeof JOB_STATUSES)[number];
export interface JobRow { job_id: string; operation: string; action: string; status: JobStatus; started_at: string; finished_at: string | null; state_hash: string; error_code: string | null; error_message: string | null; log_path: string; params: JsonObject | null; params_json: string; result: JsonObject | null; result_json: string; stop_requested?: boolean; }
export interface JobsPage extends PageMeta { workspace: string; has_database: boolean; count: number; statuses: Partial<Record<JobStatus, number>>; matched: number; filtered_after_window: boolean; jobs: JobRow[]; }
export interface JobListOptions extends PaginationParams { status?: JobStatus; }
export interface JobCancelResult { workspace: string; job_id: string; stop_requested: boolean; job: JobRow; text?: string; }
