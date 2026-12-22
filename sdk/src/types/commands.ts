import type { CommandMetadata, JsonObject, JsonValue } from './common';
import type { ConfigResult, ConfigSetResult, DiagnoseResult, EmptyArgs, VersionCommandResult } from './system';
import type { WorkspaceCommandArgs, WorkspaceCommandResult } from './workspaces';
import type { ModelMetrics, SplitName } from './models';
import type { SearchOptions, SearchSpace } from './search';

export type LibraryName = 'sklearn' | 'lightgbm' | 'xgboost' | 'torch';
export type DeviceName = 'auto' | 'cpu' | 'cuda';
export type ColumnKind = 'numeric' | 'category' | 'boolean' | 'datetime' | 'text';
export type ColumnRole = 'feature' | 'label' | 'id' | 'ignored';
export type FitOn = 'train' | 'split';
export type VotingStrategy = 'single' | 'majority' | 'weighted_average';
export type CommitMode = 'hashes' | 'best' | 'all' | 'filter' | 'uncommit';
export type PreprocessAction = 'run' | 'plan' | 'catalog';
export type UnknownPolicy = 'error' | 'unknown' | 'ignore' | 'other';

export interface VersionArgs { short?: boolean; }
export interface ConfigArgs { key?: string; }
export interface ConfigSetArgs { set: string[]; }
export type DiagnoseArgs = EmptyArgs;

export interface ColumnSplitSpec { by: 'column'; column: string; assign: Record<string, SplitName>; drop_unknown?: boolean; }
export interface RandomSplitSpec { by: 'random'; train: number; verify: number; test?: number; seed?: number; }
export interface StratifiedSplitSpec { by: 'stratified'; column: string; train: number; verify: number; test?: number; seed?: number; }
export interface TimeSplitSpec { by: 'time'; column: string; train: number; verify: number; test?: number; seed?: number; }
export interface GroupSplitSpec { by: 'group'; column: string; train: number; verify: number; test?: number; seed?: number; }
export type SplitSpec = ColumnSplitSpec | RandomSplitSpec | StratifiedSplitSpec | TimeSplitSpec | GroupSplitSpec;

export interface SchemaSpec { required?: string[]; kinds?: Record<string, ColumnKind>; allow_extra?: boolean; }
export interface PreprocessStep { type: string; name?: string; op?: string; params?: JsonObject; fit_on?: FitOn; script?: string; source?: string; }
export interface PreprocessArgs { workspace: string; action?: PreprocessAction; source?: string; source_table?: string; schema?: SchemaSpec; on_unknown?: UnknownPolicy; unknown_value?: number; steps?: PreprocessStep[]; label?: string; ids?: string[]; ignored?: string[]; seed?: number; max_rows?: number; delimiter?: string; null_token?: string; kind?: ColumnKind; }

export interface PreprocessPartColumn { name: string; kind: string; }
export interface PreprocessPart { file: string; table: string; rows: number; columns: PreprocessPartColumn[]; sha256: string; }
export interface TableReport { rows: number; columns: number; names: string[]; }
export interface HandoffReport { path: string; sha256: string; bytes: number; tables: string[]; window: number; }
export interface ScriptStepSummary { script_hash?: string; entry?: string; source_name?: string; sandbox?: string; }
export interface PreprocessStepReport { index: number; type: string; name: string; outputs?: JsonValue; notes?: string[]; rows_before?: number; rows_produced?: number; per_split?: Record<string, JsonValue>; duration_ms: number; fit_on?: FitOn; script?: ScriptStepSummary; [extra: string]: unknown; }
export interface ColumnSpec { ordinal: number; name: string; role: ColumnRole | string; kind: ColumnKind | string; encoding?: string | null; params?: JsonObject | null; base_name?: string; window_position?: number | null; }
export interface PreprocessScript { index: number; type: string; name: string; script_hash?: string; source_name?: string; fit_on?: FitOn; }
export interface PreprocessResult extends CommandMetadata { plan: boolean; stage: string; window: number; seed: number; parts: PreprocessPart[]; steps: PreprocessStepReport[]; tables: Partial<Record<SplitName, TableReport>>; handoff: Partial<HandoffReport>; columns: ColumnSpec[]; split: Record<string, JsonValue>; scripts: PreprocessScript[]; duration_ms: number; text: string; }

export interface ParameterSpec { name: string; type: string; required?: boolean; default?: JsonValue; description?: string; minimum?: number; maximum?: number; choices?: JsonValue[]; aliases?: Record<string, string>; }
export interface StepSubcategory { key: string; label: string; summary?: string; }
export interface StepCategory { key: string; label: string; summary?: string; subcategories?: StepSubcategory[]; }
export interface StepCatalogEntry { name: string; type?: string; category?: string; subcategory?: string; title?: string; summary?: string; pandas?: string; example?: string; fittable?: boolean; params?: ParameterSpec[]; [extra: string]: unknown; }
export interface PandasOperationEntry { name: string; category: string; title: string; summary: string; signature: string; example: string; builtin?: string; params: ParameterSpec[]; [extra: string]: unknown; }
export interface PandasCatalog { categories: StepCategory[]; operations: PandasOperationEntry[]; contract: Record<string, unknown>; [extra: string]: unknown; }
export interface StepRecipe { name: string; title: string; summary: string; steps: PreprocessStep[]; [extra: string]: unknown; }
export interface StepColumn { name: string; kind: string; role: string; [extra: string]: unknown; }
export interface StepCatalog { version?: number; categories?: StepCategory[]; steps: StepCatalogEntry[]; pandas?: PandasCatalog; recipes?: StepRecipe[]; columns?: StepColumn[]; pipeline?: Record<string, unknown>; python: { contract: Record<string, unknown>; steps: string[]; runtime?: string; builtin?: string }; window?: { summary?: string; flow?: Record<string, unknown> }; split?: StepCatalogEntry; [extra: string]: unknown; }
export interface AlgorithmCatalogEntry { library: LibraryName | string; algorithm: string; summary: string; params: ParameterSpec[]; device_aware: boolean; }
export interface AlgorithmCatalog { task: string; libraries: Array<{ name: string; algorithms: string[] }>; algorithms: Array<{ name: string; library: string; summary: string }>; combinations: AlgorithmCatalogEntry[]; reserved_params: string[]; metrics: string[]; text?: string; }

export interface TrainRequest { library: LibraryName | string; algorithm: string; params?: Record<string, JsonValue>; }
export interface TrainArgs { workspace: string; action?: 'run' | 'catalog'; library?: LibraryName | string; algorithm?: string; params?: Record<string, JsonValue>; algorithms?: TrainRequest[]; seed?: number; threads?: number; device?: DeviceName; }
export interface TrainModel { hash: string; library: string; algorithm: string; path: string; format: string; bytes: number; params: Record<string, JsonValue>; resolved: Record<string, JsonValue>; rows: Partial<Record<SplitName, number>>; labels: string[]; features: number; metrics: Partial<Record<SplitName, ModelMetrics>>; duration_ms: number; }
export interface TrainResult extends CommandMetadata { stage: string; applied_job: string; trained_job: string; seed: number; threads: number; device: string; rows: Partial<Record<SplitName, number>>; labels: string[]; models: TrainModel[]; model: TrainModel | null; text: string; }

export interface HyperSearchArgs { workspace: string; action?: 'run' | 'catalog'; library?: LibraryName | string; algorithm?: string; strategy?: string; space?: SearchSpace; trials?: number; metric?: string; options?: SearchOptions; time_limit_seconds?: number; seed?: number; threads?: number; device?: DeviceName; }
export interface SearchSpaceReport { strategy?: string; dimensions?: unknown[]; [extra: string]: unknown; }
export interface HyperSearchBest { trial: number; score: number | null; params: Record<string, JsonValue>; }
export interface HyperSearchHistoryEntry { trial: number; score: number | null; params: Record<string, JsonValue>; error: string | null; }
export interface HyperSearchWinner { hash: string; algorithm: string; library: string; params: Record<string, JsonValue>; metrics: Partial<Record<SplitName, ModelMetrics>>; is_best: boolean; }
export interface HyperSearchResult extends CommandMetadata { stage: string; strategy: string; metric: string; trials: number; space: SearchSpaceReport; model: HyperSearchWinner; best: HyperSearchBest; history: HyperSearchHistoryEntry[]; text: string; }
export interface HyperSearchCatalog { strategies: string[]; algorithms: AlgorithmCatalogEntry[]; metric: string; text: string; }

/** One algorithm plus the parameter range the console searches for it. */
export interface SettingsSearchAlgorithm { library: LibraryName | string; algorithm: string; space: SearchSpace; trials?: number; }

/**
 * The console's hyper-parameter search plan, stored in the workspace settings.
 *
 * `enabled` is a workspace-scoped switch: when it is on, the console hides the
 * window fields on the preprocessing page (a `split` is followed by one
 * hand-off build per window in `windows`) and the training page asks for one
 * search space per algorithm instead of a single parameter set.  The server
 * itself stores the document verbatim and does not act on the switch.
 */
export interface SettingsSearchPlan { enabled: boolean; windows?: number[]; algorithms: SettingsSearchAlgorithm[]; strategy: string; trials: number; trials_per_window?: number; metric: string; options?: SearchOptions; seed: number; device?: DeviceName | string; time_limit_seconds: number; }

/** Inference defaults the console remembers for the workspace. */
export interface SettingsInferenceDefaults { voting_strategy: VotingStrategy; teacher_forcing: boolean; }

/** The document the console keeps at `meta/settings.json`. */
export interface WorkspaceSettings { version: number; preprocess: JsonObject | null; search: SettingsSearchPlan; infer: SettingsInferenceDefaults; }

export interface SettingsArgs { workspace: string; action?: 'get' | 'set'; document?: WorkspaceSettings; }
export interface SettingsResult { settings: Partial<WorkspaceSettings> & JsonObject; exists: boolean; path: string; keys?: string[]; text: string; }

export interface CommitArgs { workspace: string; mode?: CommitMode; model_hashes?: string[]; filter_expression?: string; }
export interface CommitResult { committed?: string[]; uncommitted?: string[]; mode: CommitMode; committed_count: number; text: string; }

export interface InferRetrainConfig { every_days: number; include_train: boolean; include_verify: boolean; date_column: string; blocks: number; }
export interface InferArgs { workspace: string; input_file?: string; table?: SplitName; model_hashes?: string[]; voting_strategy?: VotingStrategy; weights?: number[] | Record<string, number>; teacher_forcing?: boolean; retrain_every_days?: number; retrain_include_train?: boolean; retrain_include_verify?: boolean; }
export interface InferResult extends CommandMetadata { stage: string; result_hash: string; input_hash: string; input_name: string; row_count: number; columns: string[]; columns_json?: string; model_hashes: string[]; voting_strategy: VotingStrategy; weights: Record<string, number> | null; retrain?: InferRetrainConfig | null; result_path: string; text: string; }

export interface CommandArgsMap { version: VersionArgs; config: ConfigArgs; 'config-set': ConfigSetArgs; diagnose: DiagnoseArgs; doctor: DiagnoseArgs; settings: SettingsArgs; workspace: WorkspaceCommandArgs; preprocess: PreprocessArgs; train: TrainArgs; 'hyper-search': HyperSearchArgs; commit: CommitArgs; infer: InferArgs; }
export interface CommandDataMap { version: VersionCommandResult; config: ConfigResult; 'config-set': ConfigSetResult; diagnose: DiagnoseResult; doctor: DiagnoseResult; settings: SettingsResult; workspace: WorkspaceCommandResult; preprocess: PreprocessResult | StepCatalog; train: TrainResult | AlgorithmCatalog; 'hyper-search': HyperSearchResult | HyperSearchCatalog; commit: CommitResult; infer: InferResult; }
export type CommandKey = keyof CommandArgsMap;
export interface CommandRunOptions { signal?: AbortSignal; timeoutMs?: number; headers?: Record<string, string>; credentials?: RequestCredentials; }
