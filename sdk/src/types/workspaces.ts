import type { UPLOAD_TARGETS } from '../constants';
export type StageName = 'empty' | 'has-data' | 'preprocessed' | 'trained' | 'committed' | 'scored';
export interface Stage { name: StageName; summary: string; }
export interface WorkspaceCounts { log: number; meta: number; 'meta/scripts': number; data: number; preprocessed: number; models: number; evaluations: number; 'infer/data': number; 'infer/result': number; }
export interface WorkspaceDirectory { key: string; path: string; purpose: string; exists: boolean; file_count: number; bytes: number; created_up_front: boolean; }
export interface WorkspaceOperation { command: string; operation: string; action: string; summary: string; available: boolean; reason?: string; }
export interface WorkspaceContext { name: string; description: string; path: string; created_at: string; updated_at: string; has_metadata: boolean; is_default: boolean; stage: Stage; counts: WorkspaceCounts; directories: WorkspaceDirectory[]; operations: WorkspaceOperation[]; has_handoff: boolean; has_database: boolean; }
export interface WorkspaceSummary { name: string; description: string; path: string; has_metadata: boolean; exists: boolean; counts: { datasets: number; models: number; infer_inputs: number; infer_results: number }; has_handoff: boolean; has_database: boolean; stage: Stage; is_default: boolean; directories: Record<string, number>; }
export interface WorkspacesList { data_root: string; default_workspace: string; count: number; workspaces: WorkspaceSummary[]; }
export interface WorkspaceFile { name: string; bytes: number; bookkeeping: boolean; }
export interface WorkspaceFiles { name: string; target: string; file_count: number; bytes: number; files: WorkspaceFile[]; }
export interface InventoryDirectory { path: string; exists: boolean; file_count: number; bytes: number; files: WorkspaceFile[]; hidden_files: number; nested_files: number; }
export interface WorkspaceInventory { name: string; total_files: number; total_bytes: number; nested_files: number; blocking_files: number; directories: Record<string, InventoryDirectory>; }
export interface CreateWorkspaceInput { name: string; description?: string; ifExists?: boolean; }
export interface CopyWorkspaceInput { name: string; target: string; description?: string; }
export interface RemoveWorkspaceOptions { force?: boolean; }
export interface RemoveWorkspaceResult { name: string; removed: boolean; files_removed: number; bytes_removed: number; }
export type UploadTarget = (typeof UPLOAD_TARGETS)[number];
export interface UploadInput { target: UploadTarget; name: string; body: Blob | ArrayBuffer | ArrayBufferView | string; overwrite?: boolean; }
export interface RemoveFileOptions { name: string; target?: 'data'; }
export interface RemoveFileResult { workspace: string; target: string; name: string; path: string; bytes: number; removed: boolean; }
export interface UploadResult { workspace: string; target: UploadTarget; name: string; bytes: number; sha256: string; path: string; created: boolean; replaced: boolean; }
export type WorkspaceCommandResult = WorkspaceContext | WorkspacesList | WorkspaceInventory | RemoveWorkspaceResult;
export interface WorkspaceCommandArgs { action?: string; name?: string; target?: string; description?: string; if_exists?: boolean; refresh?: boolean; force?: boolean; }
