import { describe, expect, it } from 'vitest';
import { FakeDreamApiError } from '../../src/errors';
import type { WorkspaceSettings } from '../../src/types/commands';
import { FetchMock, jsonError, jsonOk } from '../support/fetch-mock';
import { testClient } from '../support/client';

function body(mock: FetchMock): unknown {
  return JSON.parse(String(mock.last.body));
}

describe('CommandsResource.run', () => {
  it('posts a command and returns its data', async () => {
    const mock = new FetchMock().enqueue(
      jsonOk({ version: '1.0.0', build: 'build', major: 1, minor: 0, patch: 0 }),
    );
    const client = testClient(mock);
    const result = await client.commands.run('version', {});
    expect(result.version).toBe('1.0.0');
    expect(mock.last.url).toBe('http://127.0.0.1:8899/v1/command');
    expect(mock.last.init.method).toBe('POST');
    expect(mock.last.headers['content-type']).toBe('application/json');
    expect(body(mock)).toEqual({ name: 'version', args: {} });
  });

  it('supports the generic fallback for unknown commands', async () => {
    const mock = new FetchMock().enqueue(jsonOk({ custom: true }));
    const client = testClient(mock);
    const result = await client.commands.run('custom-thing', { value: 1 });
    expect(result).toEqual({ custom: true });
    expect(body(mock)).toEqual({
      name: 'custom-thing',
      args: { value: 1 },
    });
  });

  it('passes request options to the transport', async () => {
    const mock = new FetchMock().enqueue(jsonOk({ version: '1.0.0' }));
    const client = testClient(mock);
    const controller = new AbortController();
    await client.commands.run(
      'version',
      { short: true },
      {
        signal: controller.signal,
        timeoutMs: 5000,
        headers: { 'X-Trace': 'abc' },
        credentials: 'include',
      },
    );
    expect(mock.last.headers['x-trace']).toBe('abc');
    expect(mock.last.init.credentials).toBe('include');
    expect(mock.last.init.signal).toBeDefined();
  });

  it('passes warnings through unchanged', async () => {
    const mock = new FetchMock().enqueue(
      jsonOk({ version: '1.0.0', warnings: ['unknown argument x'] }),
    );
    const client = testClient(mock);
    const result = await client.commands.run('version', {});
    expect(result.warnings).toEqual(['unknown argument x']);
  });

  it('propagates command errors with exit codes', async () => {
    const mock = new FetchMock().enqueue(
      jsonError(
        { code: 'kInvalidArgument', number: 1000, message: 'bad args' },
        400,
        2,
      ),
    );
    const client = testClient(mock);
    const error = await client.commands
      .run('version', {})
      .catch((value: unknown) => value);
    expect(error).toBeInstanceOf(FakeDreamApiError);
    expect((error as FakeDreamApiError).exitCode).toBe(2);
  });
});

describe('CommandsResource convenience methods', () => {
  it('version uses empty args by default', async () => {
    const mock = new FetchMock().enqueue(jsonOk({ version: '1.0.0' }));
    const client = testClient(mock);
    const result = await client.commands.version();
    expect(result.version).toBe('1.0.0');
    expect(body(mock)).toEqual({ name: 'version', args: {} });
  });

  it('version forwards short', async () => {
    const mock = new FetchMock().enqueue(jsonOk({ version: '1.0.0' }));
    const client = testClient(mock);
    await client.commands.version({ short: true });
    expect(body(mock)).toEqual({ name: 'version', args: { short: true } });
  });

  it('config lists every setting', async () => {
    const mock = new FetchMock().enqueue(jsonOk({ entries: [], text: '' }));
    const client = testClient(mock);
    const result = await client.commands.config();
    expect(result.entries).toEqual([]);
    expect(body(mock)).toEqual({ name: 'config', args: {} });
  });

  it('config reads one key', async () => {
    const mock = new FetchMock().enqueue(
      jsonOk({ key: 'server.port', value: 8899, source: 'default', text: '' }),
    );
    const client = testClient(mock);
    await client.commands.config({ key: 'server.port' });
    expect(body(mock)).toEqual({
      name: 'config',
      args: { key: 'server.port' },
    });
  });

  it('configSet writes settings', async () => {
    const mock = new FetchMock().enqueue(
      jsonOk({ file: '/tmp/config.json', applied: [], text: '' }),
    );
    const client = testClient(mock);
    await client.commands.configSet({
      set: ['logging.level=debug', 'tool.threads=8'],
    });
    expect(body(mock)).toEqual({
      name: 'config-set',
      args: { set: ['logging.level=debug', 'tool.threads=8'] },
    });
  });

  it('diagnose sends an empty argument object', async () => {
    const mock = new FetchMock().enqueue(
      jsonOk({ ok: true, version: '1.0.0', checks: [], text: '' }),
    );
    const client = testClient(mock);
    const result = await client.commands.diagnose();
    expect(result.ok).toBe(true);
    expect(body(mock)).toEqual({ name: 'diagnose', args: {} });
  });

  it('doctor uses the alias command name', async () => {
    const mock = new FetchMock().enqueue(
      jsonOk({ ok: true, version: '1.0.0', checks: [], text: '' }),
    );
    const client = testClient(mock);
    await client.commands.doctor();
    expect(body(mock)).toEqual({ name: 'doctor', args: {} });
  });

  it('workspace lists workspaces', async () => {
    const mock = new FetchMock().enqueue(
      jsonOk({ data_root: '/tmp', default_workspace: 'default', count: 0, workspaces: [] }),
    );
    const client = testClient(mock);
    const result = await client.commands.workspace({ action: 'list' });
    expect('count' in result ? result.count : -1).toBe(0);
    expect(body(mock)).toEqual({
      name: 'workspace',
      args: { action: 'list' },
    });
  });

  it('workspace creates a workspace with if_exists', async () => {
    const mock = new FetchMock().enqueue(
      jsonOk({ name: 'demo', stage: { name: 'empty', summary: '' } }),
    );
    const client = testClient(mock);
    await client.commands.workspace({
      action: 'create',
      name: 'demo',
      description: 'first',
      if_exists: true,
    });
    expect(body(mock)).toEqual({
      name: 'workspace',
      args: {
        action: 'create',
        name: 'demo',
        description: 'first',
        if_exists: true,
      },
    });
  });

  it('preprocess sends the full step chain', async () => {
    const mock = new FetchMock().enqueue(
      jsonOk({ plan: false, stage: 'preprocessed', text: '' }),
    );
    const client = testClient(mock);
    await client.commands.preprocess({
      workspace: 'demo',
      source: 'prices.csv',
      label: 'next_day_up',
      ids: ['symbol'],
      steps: [
        { type: 'sort', params: { by: ['date', 'symbol'] } },
        { type: 'window', params: { n: 3, tag: 'next_day_up' } },
        {
          type: 'split',
          params: {
            split: {
              by: 'column',
              column: 'part',
              assign: { train: 'train', verify: 'verify', test: 'test' },
            },
          },
        },
      ],
    });
    expect(body(mock)).toEqual({
      name: 'preprocess',
      args: {
        workspace: 'demo',
        source: 'prices.csv',
        label: 'next_day_up',
        ids: ['symbol'],
        steps: [
          { type: 'sort', params: { by: ['date', 'symbol'] } },
          { type: 'window', params: { n: 3, tag: 'next_day_up' } },
          {
            type: 'split',
            params: {
              split: {
                by: 'column',
                column: 'part',
                assign: { train: 'train', verify: 'verify', test: 'test' },
              },
            },
          },
        ],
      },
    });
  });

  it('settings reads and replaces the workspace document', async () => {
    const saved: WorkspaceSettings = {
      version: 1,
      preprocess: { source: 'prices.csv', label: 'label', steps: [{ type: 'sort' }] },
      search: {
        enabled: true,
        windows: [2, 4],
        algorithms: [{ library: 'sklearn', algorithm: 'logistic_regression', space: { C: { choices: [0.5, 1] } }, trials: 8 }],
        strategy: 'grid',
        trials: 8,
        trials_per_window: 8,
        metric: 'balanced_accuracy',
        options: {},
        seed: 7,
        device: 'cpu',
        time_limit_seconds: 0,
      },
      infer: { voting_strategy: 'majority', teacher_forcing: false },
    };

    const read = new FetchMock().enqueue(
      jsonOk({ settings: saved, exists: true, path: 'meta/settings.json', text: '' }),
    );
    const reader = testClient(read);
    const document = await reader.commands.settings({ workspace: 'demo' });
    expect(document.exists).toBe(true);
    expect(document.settings.search?.enabled).toBe(true);
    expect(document.settings.search?.windows).toEqual([2, 4]);
    expect(body(read)).toEqual({ name: 'settings', args: { workspace: 'demo' } });

    const write = new FetchMock().enqueue(
      jsonOk({ settings: saved, exists: true, keys: ['infer', 'preprocess', 'search'], text: 'wrote 3 setting(s)' }),
    );
    const writer = testClient(write);
    const replaced = await writer.commands.settings({ workspace: 'demo', action: 'set', document: saved });
    expect(replaced.keys).toEqual(['infer', 'preprocess', 'search']);
    const sent = body(write) as { name: string; args: { document: WorkspaceSettings } };
    expect(sent.name).toBe('settings');
    // The switch and the per-algorithm ranges travel with the document.
    expect(sent.args.document.search.enabled).toBe(true);
    expect(sent.args.document.search.algorithms[0].space).toEqual({ C: { choices: [0.5, 1] } });
  });

  it('preprocess catalog requires only the workspace', async () => {
    const mock = new FetchMock().enqueue(jsonOk({ steps: [] }));
    const client = testClient(mock);
    await client.commands.preprocess({ workspace: 'demo', action: 'catalog' });
    expect(body(mock)).toEqual({
      name: 'preprocess',
      args: { workspace: 'demo', action: 'catalog' },
    });
  });

  it('train sends one algorithm', async () => {
    const mock = new FetchMock().enqueue(
      jsonOk({ stage: 'trained', models: [], text: '' }),
    );
    const client = testClient(mock);
    await client.commands.train({
      workspace: 'demo',
      library: 'sklearn',
      algorithm: 'logistic_regression',
      params: { C: 1 },
      seed: 7,
    });
    expect(body(mock)).toEqual({
      name: 'train',
      args: {
        workspace: 'demo',
        library: 'sklearn',
        algorithm: 'logistic_regression',
        params: { C: 1 },
        seed: 7,
      },
    });
  });

  it('train sends a batch', async () => {
    const mock = new FetchMock().enqueue(
      jsonOk({ stage: 'trained', models: [], text: '' }),
    );
    const client = testClient(mock);
    await client.commands.train({
      workspace: 'demo',
      algorithms: [
        { library: 'sklearn', algorithm: 'logistic_regression' },
        { library: 'torch', algorithm: 'lstm', params: { epochs: 3 } },
      ],
    });
    expect(body(mock)).toEqual({
      name: 'train',
      args: {
        workspace: 'demo',
        algorithms: [
          { library: 'sklearn', algorithm: 'logistic_regression' },
          { library: 'torch', algorithm: 'lstm', params: { epochs: 3 } },
        ],
      },
    });
  });

  it('hyperSearch sends a search space and options', async () => {
    const mock = new FetchMock().enqueue(
      jsonOk({ strategy: 'perpetual-csa', model: { hash: 'a' }, history: [], text: '' }),
    );
    const client = testClient(mock);
    await client.commands.hyperSearch({
      workspace: 'demo',
      library: 'lightgbm',
      algorithm: 'gbdt',
      strategy: 'perpetual-csa',
      trials: 12,
      metric: 'balanced_accuracy',
      space: {
        n_estimators: { min: 50, max: 500, step: 50 },
        learning_rate: { min: 0.01, max: 0.3, log: true },
      },
      options: { chains: 4, cooling: 0.9 },
      time_limit_seconds: 60,
    });
    expect(body(mock)).toEqual({
      name: 'hyper-search',
      args: {
        workspace: 'demo',
        library: 'lightgbm',
        algorithm: 'gbdt',
        strategy: 'perpetual-csa',
        trials: 12,
        metric: 'balanced_accuracy',
        space: {
          n_estimators: { min: 50, max: 500, step: 50 },
          learning_rate: { min: 0.01, max: 0.3, log: true },
        },
        options: { chains: 4, cooling: 0.9 },
        time_limit_seconds: 60,
      },
    });
  });

  it('commit by hash', async () => {
    const mock = new FetchMock().enqueue(
      jsonOk({ committed: ['a'], mode: 'hashes', committed_count: 1, text: '' }),
    );
    const client = testClient(mock);
    const result = await client.commands.commit({
      workspace: 'demo',
      mode: 'hashes',
      model_hashes: ['a'],
    });
    expect(result.committed).toEqual(['a']);
    expect(body(mock)).toEqual({
      name: 'commit',
      args: { workspace: 'demo', mode: 'hashes', model_hashes: ['a'] },
    });
  });

  it('commit by metric filter', async () => {
    const mock = new FetchMock().enqueue(
      jsonOk({ committed: [], mode: 'filter', committed_count: 0, text: '' }),
    );
    const client = testClient(mock);
    await client.commands.commit({
      workspace: 'demo',
      mode: 'filter',
      filter_expression: 'test.accuracy >= 0.6',
    });
    expect(body(mock)).toEqual({
      name: 'commit',
      args: {
        workspace: 'demo',
        mode: 'filter',
        filter_expression: 'test.accuracy >= 0.6',
      },
    });
  });

  it('withdraws committed models', async () => {
    const mock = new FetchMock().enqueue(
      jsonOk({
        uncommitted: ['a'],
        mode: 'uncommit',
        committed_count: 0,
        text: '',
      }),
    );
    const client = testClient(mock);
    const result = await client.commands.commit({
      workspace: 'demo',
      mode: 'uncommit',
      model_hashes: ['a'],
    });
    expect(result.uncommitted).toEqual(['a']);
    expect(result.committed_count).toBe(0);
    expect(body(mock)).toEqual({
      name: 'commit',
      args: { workspace: 'demo', mode: 'uncommit', model_hashes: ['a'] },
    });
  });

  it('infer scores a split with weights', async () => {
    const mock = new FetchMock().enqueue(
      jsonOk({
        stage: 'scored',
        result_hash: 'r',
        input_hash: 'i',
        input_name: 'handoff:test',
        row_count: 2,
        columns: [],
        model_hashes: ['a', 'b'],
        voting_strategy: 'weighted_average',
        weights: { a: 2, b: 1 },
        result_path: '/tmp/result.csv',
        text: '',
      }),
    );
    const client = testClient(mock);
    const result = await client.commands.infer({
      workspace: 'demo',
      table: 'test',
      model_hashes: ['a', 'b'],
      voting_strategy: 'weighted_average',
      weights: [2, 1],
      teacher_forcing: false,
    });
    expect(result.row_count).toBe(2);
    expect(body(mock)).toEqual({
      name: 'infer',
      args: {
        workspace: 'demo',
        table: 'test',
        model_hashes: ['a', 'b'],
        voting_strategy: 'weighted_average',
        weights: [2, 1],
        teacher_forcing: false,
      },
    });
  });

  it('infer accepts an input file', async () => {
    const mock = new FetchMock().enqueue(
      jsonOk({
        stage: 'scored',
        result_hash: 'r',
        input_hash: 'i',
        input_name: 'april.csv',
        row_count: 1,
        columns: [],
        model_hashes: [],
        voting_strategy: 'single',
        weights: null,
        result_path: '/tmp/result.csv',
        text: '',
      }),
    );
    const client = testClient(mock);
    await client.commands.infer({
      workspace: 'demo',
      input_file: '/tmp/fd_data/workspaces/demo/data/april.csv',
      voting_strategy: 'single',
    });
    expect(body(mock)).toEqual({
      name: 'infer',
      args: {
        workspace: 'demo',
        input_file: '/tmp/fd_data/workspaces/demo/data/april.csv',
        voting_strategy: 'single',
      },
    });
  });
});
