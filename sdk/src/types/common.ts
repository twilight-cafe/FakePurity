export type JsonPrimitive = string | number | boolean | null;
export type JsonValue = JsonPrimitive | JsonValue[] | { [key: string]: JsonValue };
export type JsonObject = { [key: string]: JsonValue };
export interface ApiErrorPayload { code: string; number: number; message: string; detail?: string; }
export interface ApiSuccess<T> { ok: true; data: T; }
export interface ApiFailure { ok: false; error: ApiErrorPayload; exit_code?: number; }
export type ApiEnvelope<T> = ApiSuccess<T> | ApiFailure;
export interface PageMeta { offset: number; limit: number; }
export interface TotalPageMeta extends PageMeta { total: number; }
export interface PaginationParams { offset?: number; limit?: number; page?: number; pageSize?: number; }
export interface CommandMetadata { job_id?: string; stage?: string; duration_ms?: number; log_path?: string; text?: string; warnings?: string[]; }
export interface FileReference { name: string; exists: boolean; bytes: number; }
