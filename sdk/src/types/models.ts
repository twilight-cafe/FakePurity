import type { FileReference, PaginationParams, PageMeta } from './common';
import type { SPLITS } from '../constants';
export type SplitName = (typeof SPLITS)[number];
export interface ModelMetrics { rows?: number; accuracy?: number; balanced_accuracy?: number; precision_macro?: number; recall_macro?: number; f1_macro?: number; f1_weighted?: number; log_loss?: number; roc_auc_ovr?: number; mcc?: number; kappa?: number; confusion_matrix?: number[][]; [metric: string]: number | number[] | number[][] | null | undefined; }
export interface ModelRow { hash: string; library: string; algorithm: string; applied_job: string; trained_job: string; is_best: boolean; committed: boolean; committed_at: string | null; created_at: string; search_job: string | null; params: Record<string, unknown>; params_json: string; metrics: Partial<Record<SplitName, ModelMetrics>> | null; metrics_json: string; labels: string[]; file: FileReference; }
export interface ModelsPage extends PageMeta { workspace: string; has_database: boolean; count: number; committed_count: number; matched: number; models: ModelRow[]; }
export interface ModelListOptions extends PaginationParams { committed?: boolean; isBest?: boolean; algorithm?: string; }
export interface DeleteModelResult { workspace: string; deleted: string; files: string[]; count: number; }
export interface EvaluationRow { split: SplitName; row: number; label: string; predicted: string; correct: boolean; confidence: number | null; }
export interface EvaluationPage extends PageMeta { workspace: string; model_hash: string; has_evaluation: boolean; split: SplitName; splits: SplitName[]; total: number; correct: number; rows: EvaluationRow[]; }
export interface EvaluationOptions extends PaginationParams { split?: SplitName; }
