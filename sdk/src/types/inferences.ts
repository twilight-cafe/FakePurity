import type { FileReference, PageMeta, PaginationParams } from './common';
export interface InferenceWeights { strategy?: string; weights?: Record<string, number>; }
export interface InferencePredictionCount { label: string; count: number; }
export interface InferenceMetrics {
  rows: number;
  accuracy: number | null;
  balanced_accuracy: number | null;
  precision_macro: number | null;
  recall_macro: number | null;
  f1_macro: number | null;
  f1_weighted: number | null;
  mcc: number | null;
  kappa: number | null;
  confusion_matrix: number[][];
  labels: string[];
}
export interface InferenceResultSummary {
  prediction_column: string;
  predictions: InferencePredictionCount[];
  feature_columns: number;
  label_count: number;
  label_column: string;
  labeled_rows: number;
  metrics: InferenceMetrics | null;
}
export interface InferenceRow { result_hash: string; input_hash: string; input_name: string; model_hash: string; job_id: string; row_count: number; columns: string[]; columns_json: string; weights: InferenceWeights | null; created_at: string; files: { result: FileReference; input: FileReference }; }
export interface InferencesPage extends PageMeta { workspace: string; has_database: boolean; count: number; inferences: InferenceRow[]; }
export interface InferenceResultPage extends PageMeta { workspace: string; result_hash: string; total: number; columns: string[]; rows: Array<Record<string, string>>; summary: InferenceResultSummary; }
export type InferenceListOptions = PaginationParams;
export type InferenceRowsOptions = PaginationParams;
