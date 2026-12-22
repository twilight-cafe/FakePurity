import type { CommandMetadata, JsonObject } from '../types/common';
import type {
  AlgorithmCatalog,
  CommandArgsMap,
  CommandDataMap,
  CommandKey,
  CommandRunOptions,
  CommitArgs,
  CommitResult,
  ConfigArgs,
  ConfigSetArgs,
  HyperSearchArgs,
  HyperSearchCatalog,
  HyperSearchResult,
  InferArgs,
  InferResult,
  PreprocessArgs,
  PreprocessResult,
  SettingsArgs,
  SettingsResult,
  StepCatalog,
  TrainArgs,
  TrainResult,
  VersionArgs,
} from '../types/commands';
import type {
  ConfigResult,
  ConfigSetResult,
  DiagnoseResult,
  VersionCommandResult,
} from '../types/system';
import type {
  WorkspaceCommandArgs,
  WorkspaceCommandResult,
} from '../types/workspaces';
import type { HttpTransport } from '../http/transport';

export class CommandsResource {
  constructor(private readonly http: HttpTransport) {}

  run<K extends CommandKey>(
    command: K,
    args: CommandArgsMap[K],
    options?: CommandRunOptions,
  ): Promise<CommandDataMap[K] & CommandMetadata>;
  run<T = JsonObject>(
    command: string,
    args?: JsonObject,
    options?: CommandRunOptions,
  ): Promise<T & CommandMetadata>;
  async run(
    command: string,
    args: object = {},
    options: CommandRunOptions = {},
  ): Promise<unknown> {
    return this.http.request('POST', '/v1/command', {
      json: { name: command, args },
      signal: options.signal,
      timeoutMs: options.timeoutMs,
      headers: options.headers,
      credentials: options.credentials,
    });
  }

  version(
    args: VersionArgs = {},
    options?: CommandRunOptions,
  ): Promise<VersionCommandResult & CommandMetadata> {
    return this.run('version', args, options);
  }

  config(
    args: ConfigArgs = {},
    options?: CommandRunOptions,
  ): Promise<ConfigResult & CommandMetadata> {
    return this.run('config', args, options);
  }

  configSet(
    args: ConfigSetArgs,
    options?: CommandRunOptions,
  ): Promise<ConfigSetResult & CommandMetadata> {
    return this.run('config-set', args, options);
  }

  diagnose(options?: CommandRunOptions): Promise<DiagnoseResult & CommandMetadata> {
    return this.run('diagnose', {}, options);
  }

  doctor(options?: CommandRunOptions): Promise<DiagnoseResult & CommandMetadata> {
    return this.run('doctor', {}, options);
  }

  workspace(
    args: WorkspaceCommandArgs = {},
    options?: CommandRunOptions,
  ): Promise<WorkspaceCommandResult & CommandMetadata> {
    return this.run('workspace', args, options);
  }

  preprocess(
    args: PreprocessArgs,
    options?: CommandRunOptions,
  ): Promise<(PreprocessResult | StepCatalog) & CommandMetadata> {
    return this.run('preprocess', args, options);
  }

  /**
   * Read or replace the workspace's saved settings document.
   *
   * `get` is a `200` with `exists: false` when the workspace has no file yet.
   * `set` replaces the whole document.  `settings.search.enabled` is the
   * workspace-scoped hyper-parameter switch the console uses: with it on the
   * preprocessing page integrates one hand-off per candidate window after the
   * split, and the training page edits one search space per algorithm.  The
   * server never acts on that switch — every command keeps its own arguments.
   */
  settings(
    args: SettingsArgs,
    options?: CommandRunOptions,
  ): Promise<SettingsResult & CommandMetadata> {
    return this.run('settings', args, options);
  }

  train(
    args: TrainArgs,
    options?: CommandRunOptions,
  ): Promise<(TrainResult | AlgorithmCatalog) & CommandMetadata> {
    return this.run('train', args, options);
  }

  hyperSearch(
    args: HyperSearchArgs,
    options?: CommandRunOptions,
  ): Promise<(HyperSearchResult | HyperSearchCatalog) & CommandMetadata> {
    return this.run('hyper-search', args, options);
  }

  commit(
    args: CommitArgs,
    options?: CommandRunOptions,
  ): Promise<CommitResult & CommandMetadata> {
    return this.run('commit', args, options);
  }

  infer(
    args: InferArgs,
    options?: CommandRunOptions,
  ): Promise<InferResult & CommandMetadata> {
    return this.run('infer', args, options);
  }
}
