import { describe, expect, it } from 'vitest';
import { FakeDreamApiError } from '../../src/errors';
import { FetchMock, jsonError, jsonOk } from '../support/fetch-mock';
import { testClient } from '../support/client';
import {
  DATASET,
  EVALUATION,
  HANDOFF,
  HISTORY,
  INFERENCES,
  JOBS,
  MODELS,
  SEARCH,
} from '../support/samples';

describe('ModelsResource', () => {
  it('lists models with the server defaults', async () => {
    const page = {
      workspace: 'demo',
      has_database: true,
      count: MODELS.length,
      committed_count: 10,
      matched: 3,
      offset: 0,
      limit: 100,
      models: MODELS.slice(0, 3),
    };
    const mock = new FetchMock().enqueue(jsonOk(page));
    const client = testClient(mock);
    const result = await client.models.list('demo');
    expect(result.models[0]?.hash).toBe(MODELS[0]?.hash);
    expect(mock.last.url).toBe('http://127.0.0.1:8899/v1/workspaces/demo/models');
  });

  it('lists models with every filter and offset pagination', async () => {
    const mock = new FetchMock().enqueue(jsonOk({ models: MODELS.slice(4, 6) }));
    const client = testClient(mock);
    await client.models.list('demo', {
      committed: true,
      isBest: false,
      algorithm: 'sklearn',
      offset: 4,
      limit: 2,
    });
    expect(mock.last.url).toBe(
      'http://127.0.0.1:8899/v1/workspaces/demo/models?offset=4&limit=2&committed=1&is_best=0&algorithm=sklearn',
    );
  });

  it('lists models with page pagination', async () => {
    const mock = new FetchMock().enqueue(jsonOk({ models: [] }));
    const client = testClient(mock);
    await client.models.list('demo', { page: 2, pageSize: 25 });
    expect(mock.last.url).toBe(
      'http://127.0.0.1:8899/v1/workspaces/demo/models?page=2&page_size=25',
    );
  });

  it('encodes a workspace name in the models path', async () => {
    const mock = new FetchMock().enqueue(jsonOk({ models: [] }));
    const client = testClient(mock);
    await client.models.list('工作 区');
    expect(mock.last.url).toContain(
      '/v1/workspaces/%E5%B7%A5%E4%BD%9C%20%E5%8C%BA/models',
    );
  });

  it('reads an evaluation with the default split', async () => {
    const page = {
      workspace: 'demo',
      model_hash: 'a'.repeat(64),
      has_evaluation: true,
      split: 'test',
      splits: ['test'],
      total: EVALUATION.length,
      correct: 10,
      offset: 0,
      limit: 5000,
      rows: EVALUATION.slice(0, 2),
    };
    const mock = new FetchMock().enqueue(jsonOk(page));
    const client = testClient(mock);
    const result = await client.models.evaluation('demo', 'a'.repeat(64));
    expect(result.rows[0]?.split).toBe(EVALUATION[0]?.split);
    expect(mock.last.url).toBe(
      `http://127.0.0.1:8899/v1/workspaces/demo/models/${'a'.repeat(64)}/evaluation`,
    );
  });

  it('reads an evaluation with a split and page size', async () => {
    const mock = new FetchMock().enqueue(jsonOk({ rows: [] }));
    const client = testClient(mock);
    await client.models.evaluation('demo', 'model hash', {
      split: 'verify',
      page: 3,
      pageSize: 10,
    });
    expect(mock.last.url).toBe(
      'http://127.0.0.1:8899/v1/workspaces/demo/models/model%20hash/evaluation?page=3&page_size=10&split=verify',
    );
  });

  it('deletes an uncommitted model', async () => {
    const mock = new FetchMock().enqueue(
      jsonOk({ workspace: 'demo', deleted: 'a'.repeat(64), files: [], count: 2 }),
    );
    const client = testClient(mock);
    const result = await client.models.remove('demo', 'a'.repeat(64));
    expect(result.deleted).toBe('a'.repeat(64));
    expect(mock.last.url).toBe(
      `http://127.0.0.1:8899/v1/workspaces/demo/models/${'a'.repeat(64)}`,
    );
    expect(mock.last.init.method).toBe('DELETE');
  });

  it('propagates a missing model', async () => {
    const mock = new FetchMock().enqueue(
      jsonError({ code: 'kNotFound', number: 1001, message: 'missing' }, 404),
    );
    const client = testClient(mock);
    await expect(
      client.models.evaluation('demo', 'a'.repeat(64)),
    ).rejects.toBeInstanceOf(FakeDreamApiError);
  });
});

describe('JobsResource', () => {
  it('lists jobs with defaults', async () => {
    const page = {
      workspace: 'demo',
      has_database: true,
      count: JOBS.length,
      statuses: { running: 1, succeeded: 2, failed: 1, cancelled: 1 },
      matched: 2,
      filtered_after_window: false,
      offset: 0,
      limit: 100,
      jobs: JOBS.slice(0, 2),
    };
    const mock = new FetchMock().enqueue(jsonOk(page));
    const client = testClient(mock);
    const result = await client.jobs.list('demo');
    expect(result.jobs[0]?.job_id).toBe(JOBS[0]?.job_id);
    expect(mock.last.url).toBe('http://127.0.0.1:8899/v1/workspaces/demo/jobs');
  });

  it('filters jobs by status with page pagination', async () => {
    const mock = new FetchMock().enqueue(jsonOk({ jobs: [] }));
    const client = testClient(mock);
    await client.jobs.list('demo', { status: 'failed', page: 2, pageSize: 5 });
    expect(mock.last.url).toBe(
      'http://127.0.0.1:8899/v1/workspaces/demo/jobs?page=2&page_size=5&status=failed',
    );
  });

  it('lists jobs with offset pagination', async () => {
    const mock = new FetchMock().enqueue(jsonOk({ jobs: [] }));
    const client = testClient(mock);
    await client.jobs.list('demo', { offset: 10, limit: 10 });
    expect(mock.last.url).toBe(
      'http://127.0.0.1:8899/v1/workspaces/demo/jobs?offset=10&limit=10',
    );
  });

  it('stops a running job', async () => {
    const reply = {
      workspace: 'demo',
      job_id: 'job-1',
      stop_requested: true,
      job: { ...JOBS[1], status: 'running', stop_requested: true },
    };
    const mock = new FetchMock().enqueue(jsonOk(reply));
    const client = testClient(mock);
    const result = await client.jobs.cancel('demo', 'job-1');
    expect(result.stop_requested).toBe(true);
    expect(result.job.status).toBe('running');
    expect(mock.last.url).toBe(
      'http://127.0.0.1:8899/v1/workspaces/demo/jobs/job-1/cancel',
    );
    expect(mock.last.init.method).toBe('POST');
  });
});

describe('InferencesResource', () => {
  it('lists inference results', async () => {
    const page = {
      workspace: 'demo',
      has_database: true,
      count: INFERENCES.length,
      offset: 0,
      limit: 100,
      inferences: INFERENCES.slice(0, 2),
    };
    const mock = new FetchMock().enqueue(jsonOk(page));
    const client = testClient(mock);
    const result = await client.inferences.list('demo');
    expect(result.inferences[0]?.result_hash).toBe(INFERENCES[0]?.result_hash);
    expect(mock.last.url).toBe(
      'http://127.0.0.1:8899/v1/workspaces/demo/inferences',
    );
  });

  it('lists inference results with page pagination', async () => {
    const mock = new FetchMock().enqueue(jsonOk({ inferences: [] }));
    const client = testClient(mock);
    await client.inferences.list('demo', { page: 3, pageSize: 20 });
    expect(mock.last.url).toBe(
      'http://127.0.0.1:8899/v1/workspaces/demo/inferences?page=3&page_size=20',
    );
  });

  it('reads result rows with the default limit', async () => {
    const page = {
      workspace: 'demo',
      result_hash: 'b'.repeat(64),
      offset: 0,
      limit: 50,
      total: 2,
      columns: ['date', 'close', 'model_prediction'],
      rows: [
        { date: '2026-01-01', close: '10.5', model_prediction: 'up' },
        { date: '2026-01-02', close: '10.7', model_prediction: 'down' },
      ],
    };
    const mock = new FetchMock().enqueue(jsonOk(page));
    const client = testClient(mock);
    const result = await client.inferences.rows('demo', 'b'.repeat(64));
    expect(result.rows[0]?.model_prediction).toBe('up');
    expect(mock.last.url).toBe(
      `http://127.0.0.1:8899/v1/workspaces/demo/inferences/${'b'.repeat(64)}`,
    );
  });

  it('reads result rows with offset and an encoded hash', async () => {
    const mock = new FetchMock().enqueue(jsonOk({ rows: [] }));
    const client = testClient(mock);
    await client.inferences.rows('demo', 'result/hash', { offset: 5, limit: 10 });
    expect(mock.last.url).toBe(
      'http://127.0.0.1:8899/v1/workspaces/demo/inferences/result%2Fhash?offset=5&limit=10',
    );
  });
});

describe('DataResource', () => {
  it('reads the test hand-off table by default', async () => {
    const page = {
      workspace: 'demo',
      has_handoff: true,
      source_job: 'job-1',
      label: 'next_day_up',
      tables: ['train', 'verify', 'test'],
      table: 'test',
      columns: [{ name: 'date', kind: 'datetime' }],
      total: HANDOFF.length,
      offset: 0,
      limit: 200,
      rows: HANDOFF.slice(0, 2),
    };
    const mock = new FetchMock().enqueue(jsonOk(page));
    const client = testClient(mock);
    const result = await client.data.handoff('demo');
    expect(result.rows[0]?.symbol).toBe(HANDOFF[0]?.symbol);
    expect(mock.last.url).toBe(
      'http://127.0.0.1:8899/v1/workspaces/demo/handoff',
    );
  });

  it('reads a specific hand-off split with page pagination', async () => {
    const mock = new FetchMock().enqueue(jsonOk({ rows: [] }));
    const client = testClient(mock);
    await client.data.handoff('demo', { table: 'train', page: 2, pageSize: 50 });
    expect(mock.last.url).toBe(
      'http://127.0.0.1:8899/v1/workspaces/demo/handoff?page=2&page_size=50&table=train',
    );
  });

  it('probes a dataset with a row budget', async () => {
    const probe = {
      workspace: 'demo',
      name: 'prices.csv',
      rows_sampled: 200,
      rows_requested: 200,
      columns: DATASET.slice(0, 3),
    };
    const mock = new FetchMock().enqueue(jsonOk(probe));
    const client = testClient(mock);
    const result = await client.data.dataset('demo', {
      name: 'prices.csv',
      rows: 200,
    });
    expect(result.columns[0]?.distinct).toHaveLength(50);
    expect(mock.last.url).toBe(
      'http://127.0.0.1:8899/v1/workspaces/demo/dataset?name=prices.csv&rows=200',
    );
  });

  it('encodes a dataset name', async () => {
    const mock = new FetchMock().enqueue(jsonOk({ columns: [] }));
    const client = testClient(mock);
    await client.data.dataset('demo', { name: 'my file#1.csv' });
    expect(mock.last.url).toContain('name=my+file%231.csv');
    expect(mock.last.url).not.toContain('rows=');
  });

  it('reads history with a workspace and page pagination', async () => {
    const page = {
      items: HISTORY.slice(0, 2),
      total: HISTORY.length,
      offset: 0,
      limit: 100,
      start_date: '2026-01-01',
      end_date: '2026-09-28',
      date_field: 'date',
      label_field: 'label',
    };
    const mock = new FetchMock().enqueue(jsonOk(page));
    const client = testClient(mock);
    const result = await client.data.history({
      workspace: 'demo',
      page: 1,
      pageSize: 100,
    });
    expect(result.items[0]?.split).toBe(HISTORY[0]?.split);
    expect(mock.last.url).toBe(
      'http://127.0.0.1:8899/v1/history?page=1&page_size=100&workspace=demo',
    );
  });

  it('reads history with date bounds and offset pagination', async () => {
    const mock = new FetchMock().enqueue(jsonOk({ items: [] }));
    const client = testClient(mock);
    await client.data.history({
      workspace: 'demo',
      startDate: '2026-01-01',
      endDate: '2026-01-31',
      offset: 10,
      limit: 20,
    });
    expect(mock.last.url).toBe(
      'http://127.0.0.1:8899/v1/history?offset=10&limit=20&workspace=demo&start_date=2026-01-01&end_date=2026-01-31',
    );
  });

  it('propagates a missing hand-off database', async () => {
    const mock = new FetchMock().enqueue(
      jsonError({ code: 'kNotFound', number: 1001, message: 'no handoff' }, 404),
    );
    const client = testClient(mock);
    await expect(
      client.data.history({ workspace: 'demo' }),
    ).rejects.toBeInstanceOf(FakeDreamApiError);
  });
});

describe('ScriptsResource', () => {
  it('lists saved scripts', async () => {
    const page = {
      workspace: 'demo',
      count: 1,
      scripts: [{ name: 'step.py', bytes: 12, sha256: 'c'.repeat(64) }],
    };
    const mock = new FetchMock().enqueue(jsonOk(page));
    const client = testClient(mock);
    const result = await client.scripts.list('demo');
    expect(result.scripts[0]?.name).toBe('step.py');
    expect(mock.last.url).toBe(
      'http://127.0.0.1:8899/v1/workspaces/demo/scripts',
    );
  });
});

describe('SearchResource', () => {
  it('reads the newest search trials', async () => {
    const page = {
      workspace: 'demo',
      has_database: true,
      job_id: 'search-job',
      count: SEARCH.length,
      offset: 0,
      limit: 500,
      trials: SEARCH.slice(0, 3),
    };
    const mock = new FetchMock().enqueue(jsonOk(page));
    const client = testClient(mock);
    const result = await client.search.trials('demo');
    expect(result.trials[0]?.trial).toBe(0);
    expect(mock.last.url).toBe(
      'http://127.0.0.1:8899/v1/workspaces/demo/search',
    );
  });

  it('reads one search job with offset pagination', async () => {
    const mock = new FetchMock().enqueue(jsonOk({ trials: [] }));
    const client = testClient(mock);
    await client.search.trials('demo', { jobId: 'search-job', offset: 5, limit: 5 });
    expect(mock.last.url).toBe(
      'http://127.0.0.1:8899/v1/workspaces/demo/search?offset=5&limit=5&job_id=search-job',
    );
  });

  it('reads search trials with page pagination', async () => {
    const mock = new FetchMock().enqueue(jsonOk({ trials: [] }));
    const client = testClient(mock);
    await client.search.trials('demo', { page: 2, pageSize: 10 });
    expect(mock.last.url).toBe(
      'http://127.0.0.1:8899/v1/workspaces/demo/search?page=2&page_size=10',
    );
  });
});
