---
title: Command channel
description: Typed helpers for all eleven commands, the argument and result maps, and how to bypass them with run().
---

Every write operation goes through `POST /v1/command`. The SDK provides one typed
helper per command plus a generic `run` for anything a future server adds.

## Helpers

```ts
client.commands.version(args?, options?)      → VersionCommandResult
client.commands.config(args?, options?)       → ConfigResult
client.commands.configSet(args, options?)     → ConfigSetResult
client.commands.diagnose(options?)            → DiagnoseResult
client.commands.doctor(options?)              → DiagnoseResult
client.commands.settings(args, options?)      → SettingsResult
client.commands.workspace(args?, options?)    → WorkspaceCommandResult
client.commands.preprocess(args, options?)    → PreprocessResult | StepCatalog
client.commands.train(args, options?)         → TrainResult | AlgorithmCatalog
client.commands.hyperSearch(args, options?)   → HyperSearchResult | HyperSearchCatalog
client.commands.commit(args, options?)        → CommitResult
client.commands.infer(args, options?)         → InferResult
```

`commit` accepts `mode: 'uncommit'` with `model_hashes`; its result then carries
`uncommitted` and the remaining `committed_count` instead of `committed`.

Each result is intersected with:

```ts
interface CommandMetadata {
  job_id?: string;
  stage?: string;
  duration_ms?: number;
  log_path?: string;
  text?: string;
  warnings?: string[];
}
```

`warnings` is where the server reports argument keys it did not recognise. The
SDK does not reject them; the command still succeeds. Treat a non-empty
`warnings` as a signal that the request is ahead of the server build.

## Argument map

```ts
type CommandArgsMap = {
  version: { short?: boolean };
  config: { key?: string };
  'config-set': { set: string[] };
  diagnose: Record<string, never>;
  doctor: Record<string, never>;
  settings: { workspace: string; action?: 'get' | 'set'; document?: WorkspaceSettings };
  workspace: {
    action?: string; name?: string; description?: string;
    if_exists?: boolean; refresh?: boolean; force?: boolean;
  };
  preprocess: PreprocessArgs;
  train: TrainArgs;
  'hyper-search': HyperSearchArgs;
  commit: CommitArgs;
  infer: InferArgs;
};
```

### `WorkspaceSettings`

`settings` is the one command whose document the client owns: the server stores
`meta/settings.json` verbatim. The SDK types it so the workspace-scoped
hyper-parameter switch travels with the rest of the document.

```ts
interface WorkspaceSettings {
  version: number;
  preprocess: JsonObject | null;          // the recipe the preprocessing page ran
  search: {
    enabled: boolean;                     // the workspace-scoped switch
    windows?: number[];                   // optional window candidates
    algorithms: {
      library: string;
      algorithm: string;
      space: SearchSpace;
      trials?: number;                    // this algorithm's search budget
    }[];
    strategy: string;
    trials: number;                       // default budget for new algorithms
    trials_per_window?: number;           // legacy field kept for old documents
    metric: string;
    options?: SearchOptions;
    seed: number;
    device?: string;
    time_limit_seconds: number;
  };
  infer: { voting_strategy: VotingStrategy; teacher_forcing: boolean };
}
```

What `search.enabled` changes is **console behaviour, not server behaviour**:

| Page | Switch off | Switch on |
|---|---|---|
| 预处理 | one flow chain ending in the split flow | unchanged: the console hides nothing, the chain still runs once |
| 训练 | one algorithm and one parameter set per run | one search space per algorithm; the page only edits ranges, it does not fit models |
| 超参搜索 | n/a | runs one `hyper-search` per algorithm, each with its own `trials` budget |
| 模型 | commit what training produced | additionally offers the best model of each algorithm, still committed by hand |

Every command keeps its own arguments: a direct
`client.commands.hyperSearch({ workspace, library, algorithm, trials })` call
still trains and searches, switch or no switch.

```ts
const document = await client.commands.settings({ workspace: 'demo' });
if (!document.exists) {
  await client.commands.settings({
    workspace: 'demo',
    action: 'set',
    document: {
      version: 1,
      preprocess: null,
      search: {
        enabled: true, windows: [2, 4],
        algorithms: [{ library: 'sklearn', algorithm: 'logistic_regression',
                       space: { C: { choices: [0.5, 1] } }, trials: 8 }],
        strategy: 'grid', trials: 8, metric: 'balanced_accuracy',
        options: {}, seed: 7, device: 'cpu', time_limit_seconds: 0,
      },
      infer: { voting_strategy: 'single', teacher_forcing: true },
    },
  });
}
```

### `PreprocessArgs`

```ts
interface PreprocessArgs {
  workspace: string;
  action?: 'run' | 'plan' | 'catalog';
  source?: string;
  source_table?: string;
  schema?: SchemaSpec;
  on_unknown?: 'error' | 'unknown' | 'ignore' | 'other';
  unknown_value?: number;
  steps?: PreprocessStep[];
  label?: string; ids?: string[]; ignored?: string[];
  seed?: number; max_rows?: number;
  delimiter?: string; null_token?: string;
  kind?: 'numeric' | 'category' | 'boolean' | 'datetime' | 'text';
}
```

```ts
interface ColumnSplitSpec {
  by: 'column'; column: string; assign: Record<string, 'train' | 'verify' | 'test'>;
  drop_unknown?: boolean;
}
interface RandomSplitSpec {
  by: 'random'; train: number; verify: number; test?: number; seed?: number;
}
interface StratifiedSplitSpec {
  by: 'stratified'; column: string; train: number; verify: number; test?: number; seed?: number;
}
interface TimeSplitSpec {
  by: 'time'; column: string; train: number; verify: number; test?: number; seed?: number;
}
interface GroupSplitSpec {
  by: 'group'; column: string; train: number; verify: number; test?: number; seed?: number;
}
type SplitSpec = ColumnSplitSpec | RandomSplitSpec | StratifiedSplitSpec | TimeSplitSpec | GroupSplitSpec;

interface SchemaSpec {
  required?: string[];
  kinds?: Record<string, 'numeric' | 'category' | 'boolean' | 'datetime' | 'text'>;
  allow_extra?: boolean;
}
interface PreprocessStep {
  type: string; name?: string; op?: string; params?: JsonObject;
  fit_on?: 'train' | 'split'; script?: string; source?: string;
}
```

A built-in flow is `{ type: 'scale', params: { columns: ['close'] } }`; a pandas
operation is `{ type: 'pandas', op: 'query', params: { expression: 'close > 0' } }`;
a user script is `{ type: 'python', source: 'def run(ctx, df): ...' }`. The
special flows are `{ type: 'window', params: { n: 3 } }` and
`{ type: 'split', params: { split: { by: 'random', train: 0.8, verify: 0.2 } } }`;
every chain needs exactly one split and the window must precede it. The catalogue
(`action: 'catalog'`) lists the categorised `steps`, `pandas.operations`,
`recipes`, the current `columns`, and — once a hand-off exists — the versioned
`pipeline` document with the fitted flow state and unknown-value policy.

`PreprocessResult` includes `plan`, `stage`, `window`, `seed`, `parts[]`,
`steps[]`, `tables{}`, `handoff{}`, `columns[]`, `split{}`, `scripts[]`.
`action: 'catalog'` resolves to `StepCatalog` instead.

### `TrainArgs`

```ts
interface TrainArgs {
  workspace: string;
  action?: 'run' | 'catalog';
  library?: 'sklearn' | 'lightgbm' | 'xgboost' | 'torch' | string;
  algorithm?: string;
  params?: Record<string, JsonValue>;
  algorithms?: Array<{ library: string; algorithm: string; params?: JsonObject }>;
  seed?: number; threads?: number;
  device?: 'auto' | 'cpu' | 'cuda';
}
```

`TrainResult` carries `models[]` and, when exactly one model was trained,
`model`. Each `TrainModel` has `hash`, `library`, `algorithm`, `path`, `format`,
`bytes`, `params`, `resolved`, `rows`, `labels`, `features`, `metrics` and
`duration_ms`.

### `HyperSearchArgs` and `CommitArgs`

```ts
interface HyperSearchArgs {
  workspace: string; action?: 'run' | 'catalog';
  library?: string; algorithm?: string;
  strategy?: 'random' | 'grid' | 'bayesian' | 'annealing' | 'annealing-multi' | 'perpetual-csa' | 'quantum-annealing';
  space?: Record<string, { min?: number; max?: number; step?: number; log?: boolean }
                       | { choices: JsonValue[] }>;
  trials?: number; metric?: string;
  options?: { t0?: number; tmin?: number; cooling?: number; chains?: number;
              reheat?: number; coupling?: number; radius_min?: number; radius_max?: number };
  time_limit_seconds?: number;
  seed?: number; threads?: number; device?: 'auto' | 'cpu' | 'cuda';
}

interface CommitArgs {
  workspace: string;
  mode?: 'hashes' | 'best' | 'all' | 'filter' | 'uncommit';
  model_hashes?: string[];
  filter_expression?: string;
}
```

### `InferArgs`

```ts
interface InferArgs {
  workspace: string;
  input_file?: string;                 // absolute, inside data/ or infer/data/
  table?: 'train' | 'verify' | 'test'; // exactly one of the two
  model_hashes?: string[];
  voting_strategy?: 'single' | 'majority' | 'weighted_average';
  weights?: number[] | Record<string, number>;
  teacher_forcing?: boolean;
  retrain_every_days?: number;     // >0: labeled table=test only
  retrain_include_train?: boolean;
  retrain_include_verify?: boolean;
}
```

`InferResult` carries `stage`, `result_hash`, `input_hash`, `input_name`,
`row_count`, `columns`, `model_hashes`, `voting_strategy`, `weights`,
`result_path`, `text` and, when rolling retraining is on, `retrain` with
`every_days`, `include_train`, `include_verify`, `date_column` and `blocks`.
Retraining refits each model for every calendar-day block of the test split and
writes the merged predictions to one result file; the model files stay as they
were. Without a date column, blocks are consecutive rows and `date_column` is
an empty string.

## Generic `run`

```ts
await client.commands.run('version', { short: true });
await client.commands.run('config', { key: 'server.port' });
await client.commands.run('diagnose');
await client.commands.run('preprocess', { workspace: 'demo', /* … */ });
```

Two overloads:

```ts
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
```

Use the first when the command is known: the argument shape and the result type
are checked. Use the second for a command this SDK version does not know yet;
the result is whatever the server returned, plus the metadata.

```ts
const custom = await client.commands.run<{ answer: number }>('new-command', { x: 1 });
```

## Per-call options

```ts
interface CommandRunOptions {
  signal?: AbortSignal;
  timeoutMs?: number;
  headers?: Record<string, string>;
  credentials?: RequestCredentials;
}
```

A training call should normally keep the client's `timeoutMs: 0`; a UI often
wants a shorter timeout for the read views and none for the command:

```ts
const client = createFakeDreamClient({ timeoutMs: 5_000 });

await client.commands.train(
  { workspace: 'demo', library: 'lightgbm', algorithm: 'gbdt' },
  { timeoutMs: 0, signal: cancel.signal },
);
```

## Errors

All helpers throw the same typed errors as the read resources:
`FakeDreamApiError` for a server envelope, `FakeDreamNetworkError` for transport
failure, `FakeDreamProtocolError` for a malformed response,
`FakeDreamTimeoutError` for the SDK timeout, `FakeDreamValidationError` for a
client-side argument problem. See [Errors and pagination](/sdk/errors/).

## Streaming progress

Commands are synchronous from the HTTP point of view. To show progress, subscribe
before sending:

```ts
const subscription = client.events.subscribe({
  onEvent(event) {
    if (event.event === 'progress') {
      console.log(event.stage, event.current, event.total);
    }
  },
});

await client.commands.train({ workspace: 'demo', library: 'torch', algorithm: 'xlstm' });
subscription.close();
```

See [Events](/sdk/events/) for the event union and lifecycle rules.
