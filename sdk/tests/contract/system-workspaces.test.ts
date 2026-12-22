import { describe, expect, it } from 'vitest';
import {
  FakeDreamApiError,
} from '../../src/errors';
import {
  FetchMock,
  jsonError,
  jsonOk,
} from '../support/fetch-mock';
import { testClient } from '../support/client';
import type {
  WorkspaceContext,
  WorkspacesList,
} from '../../src/types/workspaces';

const CONTEXT: WorkspaceContext = {
  name: 'demo',
  description: 'first run',
  path: '/tmp/fd_data/workspaces/demo',
  created_at: '2026-10-20T10:15:00+08:00',
  updated_at: '2026-10-20T10:16:00+08:00',
  has_metadata: true,
  is_default: false,
  stage: { name: 'trained', summary: '2 trained model(s)' },
  counts: {
    log: 3,
    meta: 2,
    'meta/scripts': 0,
    data: 1,
    preprocessed: 3,
    models: 2,
    evaluations: 2,
    'infer/data': 0,
    'infer/result': 0,
  },
  directories: [
    {
      key: 'data',
      path: '/tmp/fd_data/workspaces/demo/data',
      purpose: 'datasets',
      exists: true,
      file_count: 1,
      bytes: 254,
      created_up_front: true,
    },
  ],
  operations: [
    {
      command: 'train',
      operation: 'train',
      action: '',
      summary: 'fit models',
      available: true,
    },
  ],
  has_handoff: true,
  has_database: true,
};

const LIST: WorkspacesList = {
  data_root: '/tmp/fd_data',
  default_workspace: 'default',
  count: 1,
  workspaces: [
    {
      name: 'demo',
      description: 'first run',
      path: '/tmp/fd_data/workspaces/demo',
      has_metadata: true,
      exists: true,
      counts: { datasets: 1, models: 2, infer_inputs: 0, infer_results: 0 },
      has_handoff: true,
      has_database: true,
      stage: { name: 'trained', summary: '2 trained model(s)' },
      is_default: false,
      directories: { data: 1, models: 2 },
    },
  ],
};

describe('SystemResource', () => {
  it('reads health', async () => {
    const mock = new FetchMock().enqueue(
      jsonOk({
        status: 'ok',
        version: '1.0.0',
        build: 'cpython-3.13',
        pid: 42,
        subscribers: 1,
        data_root: '/tmp/fd_data',
        workspaces: 2,
        events: true,
      }),
    );
    const client = testClient(mock);
    const result = await client.system.health();
    expect(result.status).toBe('ok');
    expect(result.pid).toBe(42);
    expect(mock.last.url).toBe('http://127.0.0.1:8899/v1/health');
    expect(mock.last.init.method).toBe('GET');
  });

  it('reads the server version', async () => {
    const mock = new FetchMock().enqueue(
      jsonOk({ version: '1.0.0', build: 'build', major: 1, minor: 0, patch: 0 }),
    );
    const client = testClient(mock);
    const result = await client.system.version();
    expect(result).toEqual({
      version: '1.0.0',
      build: 'build',
      major: 1,
      minor: 0,
      patch: 0,
    });
    expect(mock.last.url).toBe('http://127.0.0.1:8899/v1/version');
  });

  it('reads the command document', async () => {
    const document = {
      count: 1,
      commands: [
        {
          name: 'train',
          summary: 'train',
          description: '',
          synopsis: 'train',
          aliases: [],
          scope_workspace: true,
          positionals: [],
          options: [],
        },
      ],
      aliases: { doctor: 'diagnose' },
      text: 'commands',
    };
    const mock = new FetchMock().enqueue(jsonOk(document));
    const client = testClient(mock);
    const result = await client.system.commands();
    expect(result.count).toBe(1);
    expect(result.aliases.doctor).toBe('diagnose');
    expect(mock.last.url).toBe('http://127.0.0.1:8899/v1/commands');
  });

  it('reads general help without a query string', async () => {
    const mock = new FetchMock().enqueue(jsonOk({ text: 'all commands' }));
    const client = testClient(mock);
    const result = await client.system.help();
    expect(result.text).toBe('all commands');
    expect(mock.last.url).toBe('http://127.0.0.1:8899/v1/help');
  });

  it('reads command help with an encoded command name', async () => {
    const mock = new FetchMock().enqueue(jsonOk({ text: 'infer help' }));
    const client = testClient(mock);
    const result = await client.system.help('hyper search');
    expect(result.text).toBe('infer help');
    expect(mock.last.url).toBe(
      'http://127.0.0.1:8899/v1/help?command=hyper+search',
    );
  });

  it('propagates a system route error', async () => {
    const mock = new FetchMock().enqueue(
      jsonError({ code: 'kInternal', number: 5000, message: 'boom' }, 500),
    );
    const client = testClient(mock);
    await expect(client.system.health()).rejects.toBeInstanceOf(FakeDreamApiError);
  });
});

describe('WorkspacesResource', () => {
  it('lists workspaces', async () => {
    const mock = new FetchMock().enqueue(jsonOk(LIST));
    const client = testClient(mock);
    const result = await client.workspaces.list();
    expect(result.count).toBe(1);
    expect(result.default_workspace).toBe('default');
    expect(mock.last.url).toBe('http://127.0.0.1:8899/v1/workspaces');
  });

  it('creates a workspace with a description and ifExists', async () => {
    const mock = new FetchMock().enqueue(jsonOk(CONTEXT, 201));
    const client = testClient(mock);
    const result = await client.workspaces.create({
      name: 'demo',
      description: 'first run',
      ifExists: true,
    });
    expect(result.name).toBe('demo');
    expect(mock.last.url).toBe('http://127.0.0.1:8899/v1/workspaces');
    expect(mock.last.init.method).toBe('POST');
    expect(JSON.parse(String(mock.last.body))).toEqual({
      name: 'demo',
      description: 'first run',
      if_exists: true,
    });
  });

  it('creates a workspace with only a name', async () => {
    const mock = new FetchMock().enqueue(jsonOk(CONTEXT, 201));
    const client = testClient(mock);
    await client.workspaces.create({ name: 'demo' });
    expect(JSON.parse(String(mock.last.body))).toEqual({ name: 'demo' });
  });

  it('copies a workspace through the command endpoint', async () => {
    const mock = new FetchMock().enqueue(jsonOk(CONTEXT));
    const client = testClient(mock);
    const result = await client.workspaces.copy({
      name: 'demo',
      target: 'demo-copy',
      description: 'clone',
    });
    expect(result.name).toBe('demo');
    expect(mock.last.url).toBe('http://127.0.0.1:8899/v1/command');
    expect(mock.last.init.method).toBe('POST');
    expect(JSON.parse(String(mock.last.body))).toEqual({
      name: 'workspace',
      args: {
        action: 'copy',
        name: 'demo',
        target: 'demo-copy',
        description: 'clone',
      },
    });
  });

  it('copies a workspace without a description', async () => {
    const mock = new FetchMock().enqueue(jsonOk(CONTEXT));
    const client = testClient(mock);
    await client.workspaces.copy({ name: 'demo', target: 'demo-copy' });
    expect(JSON.parse(String(mock.last.body))).toEqual({
      name: 'workspace',
      args: {
        action: 'copy',
        name: 'demo',
        target: 'demo-copy',
      },
    });
  });

  it('reads a workspace through get', async () => {
    const mock = new FetchMock().enqueue(jsonOk(CONTEXT));
    const client = testClient(mock);
    const result = await client.workspaces.get('demo');
    expect(result.counts.data).toBe(1);
    expect(mock.last.url).toBe('http://127.0.0.1:8899/v1/workspaces/demo');
  });

  it('reads the workspace context endpoint', async () => {
    const mock = new FetchMock().enqueue(jsonOk(CONTEXT));
    const client = testClient(mock);
    await client.workspaces.context('demo');
    expect(mock.last.url).toBe('http://127.0.0.1:8899/v1/workspaces/demo');
  });

  it('encodes a workspace name in the path', async () => {
    const mock = new FetchMock().enqueue(jsonOk(CONTEXT));
    const client = testClient(mock);
    await client.workspaces.context('工作 区');
    expect(mock.last.url).toBe(
      'http://127.0.0.1:8899/v1/workspaces/%E5%B7%A5%E4%BD%9C%20%E5%8C%BA',
    );
  });

  it('reads inventory', async () => {
    const inventory = {
      name: 'demo',
      total_files: 1,
      total_bytes: 10,
      nested_files: 0,
      blocking_files: 0,
      directories: {},
    };
    const mock = new FetchMock().enqueue(jsonOk(inventory));
    const client = testClient(mock);
    const result = await client.workspaces.inventory('demo');
    expect(result.total_files).toBe(1);
    expect(mock.last.url).toBe(
      'http://127.0.0.1:8899/v1/workspaces/demo/inventory',
    );
  });

  it('reads the data-directory file list without a full inventory', async () => {
    const listing = {
      name: 'demo',
      target: 'data',
      file_count: 1,
      bytes: 10,
      files: [{ name: 'data/prices.csv', bytes: 10, bookkeeping: false }],
    };
    const mock = new FetchMock().enqueue(jsonOk(listing));
    const client = testClient(mock);
    const result = await client.workspaces.files('demo');
    expect(result.files[0].name).toBe('data/prices.csv');
    expect(mock.last.url).toBe(
      'http://127.0.0.1:8899/v1/workspaces/demo/files?target=data',
    );
  });

  it('reads another fixed directory when asked', async () => {
    const listing = {
      name: 'demo',
      target: 'meta/scripts',
      file_count: 0,
      bytes: 0,
      files: [],
    };
    const mock = new FetchMock().enqueue(jsonOk(listing));
    const client = testClient(mock);
    await client.workspaces.files('demo', { target: 'meta/scripts' });
    expect(mock.last.url).toBe(
      'http://127.0.0.1:8899/v1/workspaces/demo/files?target=meta%2Fscripts',
    );
  });

  it('removes a workspace with force', async () => {
    const mock = new FetchMock().enqueue(
      jsonOk({ name: 'demo', removed: true, files_removed: 2, bytes_removed: 20 }),
    );
    const client = testClient(mock);
    const result = await client.workspaces.remove('demo', { force: true });
    expect(result.removed).toBe(true);
    expect(mock.last.init.method).toBe('DELETE');
    expect(mock.last.url).toBe(
      'http://127.0.0.1:8899/v1/workspaces/demo?force=1',
    );
  });

  it('removes a workspace without a force query by default', async () => {
    const mock = new FetchMock().enqueue(
      jsonOk({ name: 'demo', removed: true, files_removed: 0, bytes_removed: 0 }),
    );
    const client = testClient(mock);
    await client.workspaces.remove('demo');
    expect(mock.last.url).toBe('http://127.0.0.1:8899/v1/workspaces/demo');
  });

  it('sends force=0 when force is explicitly false', async () => {
    const mock = new FetchMock().enqueue(
      jsonOk({ name: 'demo', removed: true, files_removed: 0, bytes_removed: 0 }),
    );
    const client = testClient(mock);
    await client.workspaces.remove('demo', { force: false });
    expect(mock.last.url).toContain('force=0');
  });

  it('propagates a workspace conflict', async () => {
    const mock = new FetchMock().enqueue(
      jsonError(
        { code: 'kConflict', number: 1002, message: 'already exists' },
        409,
        3,
      ),
    );
    const client = testClient(mock);
    const error = await client.workspaces
      .create({ name: 'demo' })
      .catch((value: unknown) => value);
    expect(error).toBeInstanceOf(FakeDreamApiError);
    expect((error as FakeDreamApiError).exitCode).toBe(3);
  });

  it('removes one dataset from data/', async () => {
    const mock = new FetchMock().enqueue(
      jsonOk({ removed: true, name: 'prices.csv', bytes: 8 }),
    );
    const client = testClient(mock);
    const result = await client.workspaces.removeFile('demo', { name: 'prices.csv' });
    expect(result.removed).toBe(true);
    expect(mock.last.init.method).toBe('DELETE');
    expect(mock.last.url).toBe(
      'http://127.0.0.1:8899/v1/workspaces/demo/files?target=data&name=prices.csv',
    );
  });

  it('uploads a file through the workspace resource', async () => {
    const mock = new FetchMock().enqueue(jsonOk({ created: true }));
    const client = testClient(mock);
    const result = await client.workspaces.upload('demo', {
      target: 'data',
      name: 'prices.csv',
      body: 'a,b\n',
    });
    expect(result.created).toBe(true);
    expect(mock.last.url).toBe(
      'http://127.0.0.1:8899/v1/workspaces/demo/files?target=data&name=prices.csv',
    );
  });
});
