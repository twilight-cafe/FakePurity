import { describe, expect, it, vi } from 'vitest';

import { main, USAGE } from '../../src/cli';
import { FakeDreamApiError, FakeDreamError, FakeDreamValidationError } from '../../src/errors';
import type { FakeDreamClient, FakeDreamClientOptions } from '../../src/client';

interface Recorder {
  out: string[];
  err: string[];
  io: { out(line: string): void; err(line: string): void };
}

function recorder(): Recorder {
  const out: string[] = [];
  const err: string[] = [];
  return { out, err, io: { out: (line) => out.push(line), err: (line) => err.push(line) } };
}

interface Harness {
  client: FakeDreamClient;
  options: FakeDreamClientOptions[];
}

function harness(overrides: Partial<Record<string, unknown>> = {}): Harness {
  const client = {
    baseUrl: 'http://127.0.0.1:8899',
    system: {
      health: vi.fn(async () => ({ status: 'ok', version: '2.1.0' })),
      version: vi.fn(async () => ({ version: '2.1.0' })),
      commands: vi.fn(async () => ({ count: 10, commands: [], aliases: {} })),
    },
    workspaces: {
      list: vi.fn(async () => ({ workspaces: [] })),
    },
    commands: {
      run: vi.fn(async () => ({ applied: true })),
    },
    events: {
      async *iterate() {
        yield { event: 'ready', protocol: 'ndjson/1' };
        yield { event: 'log', level: 'info', message: 'one' };
        yield { event: 'log', level: 'info', message: 'two' };
      },
    },
    ...overrides,
  } as unknown as FakeDreamClient;
  const options: FakeDreamClientOptions[] = [];
  return { client, options };
}

function depsFor(harnessed: Harness, rec: Recorder) {
  return {
    io: rec.io,
    createClient: (options: FakeDreamClientOptions) => {
      harnessed.options.push(options);
      return harnessed.client;
    },
  };
}

describe('CLI usage', () => {
  it('prints the usage text for --help without creating a client', async () => {
    const rec = recorder();
    const create = vi.fn();
    const code = await main(['--help'], { io: rec.io, createClient: create });
    expect(code).toBe(0);
    expect(rec.out).toEqual([USAGE]);
    expect(create).not.toHaveBeenCalled();
    expect(USAGE).toContain('--base-url <url>');
  });

  it('rejects an unknown option with exit code 2', async () => {
    const rec = recorder();
    const code = await main(['--wat'], { io: rec.io });
    expect(code).toBe(2);
    expect(rec.err.join('\n')).toContain('unknown option --wat');
    expect(rec.err.join('\n')).toContain('usage:');
  });

  it('rejects a missing option value', async () => {
    const rec = recorder();
    const code = await main(['--base-url'], { io: rec.io });
    expect(code).toBe(2);
    expect(rec.err[0]).toContain('--base-url needs a value');
  });

  it('rejects a non-positive event count', async () => {
    const rec = recorder();
    const code = await main(['--count', '0', 'events'], { io: rec.io });
    expect(code).toBe(2);
    expect(rec.err[0]).toContain('--count must be a positive integer');
  });

  it('reports a client construction failure', async () => {
    const rec = recorder();
    const code = await main(['health'], {
      io: rec.io,
      createClient: () => {
        throw new FakeDreamValidationError('bad base URL', 'baseUrl');
      },
    });
    expect(code).toBe(2);
    expect(rec.err[0]).toBe('bad base URL');
  });
});

describe('CLI requests', () => {
  it('runs health and prints stable JSON', async () => {
    const rec = recorder();
    const h = harness();
    const code = await main(['health'], depsFor(h, rec));
    expect(code).toBe(0);
    expect(JSON.parse(rec.out[0] as string)).toEqual({ status: 'ok', version: '2.1.0' });
    expect(h.options[0]).toEqual({});
  });

  it('runs version and commands', async () => {
    const rec = recorder();
    const h = harness();
    expect(await main(['version'], depsFor(h, rec))).toBe(0);
    expect(JSON.parse(rec.out[0] as string)).toEqual({ version: '2.1.0' });
    rec.out.length = 0;
    expect(await main(['commands'], depsFor(h, rec))).toBe(0);
    expect(JSON.parse(rec.out[0] as string)).toMatchObject({ count: 10 });
  });

  it('lists workspaces', async () => {
    const rec = recorder();
    const h = harness();
    expect(await main(['workspaces'], depsFor(h, rec))).toBe(0);
    expect(JSON.parse(rec.out[0] as string)).toEqual({ workspaces: [] });
  });

  it('forwards a base URL', async () => {
    const rec = recorder();
    const h = harness();
    const code = await main(['--base-url', 'http://127.0.0.1:9000', 'health'], depsFor(h, rec));
    expect(code).toBe(0);
    expect(h.options[0]).toEqual({ baseUrl: 'http://127.0.0.1:9000' });
  });

  it('runs a command with JSON args and a workspace', async () => {
    const rec = recorder();
    const h = harness();
    const code = await main(
      ['--args', '{"seed":3}', '--workspace', 'demo', 'run', 'train'],
      depsFor(h, rec),
    );
    expect(code).toBe(0);
    expect(h.client.commands.run).toHaveBeenCalledWith('train', { seed: 3, workspace: 'demo' });
    expect(JSON.parse(rec.out[0] as string)).toEqual({ applied: true });
  });

  it('rejects invalid JSON args', async () => {
    const rec = recorder();
    const h = harness();
    const code = await main(['--args', '{', 'run', 'train'], depsFor(h, rec));
    expect(code).toBe(1);
    expect(rec.err[0]).toContain('--args must be valid JSON');
  });

  it('rejects non-object args', async () => {
    const rec = recorder();
    const h = harness();
    expect(await main(['--args', '[]', 'run', 'train'], depsFor(h, rec))).toBe(1);
    expect(rec.err[0]).toContain('JSON object');
  });

  it('requires a command name for run', async () => {
    const rec = recorder();
    const h = harness();
    expect(await main(['run'], depsFor(h, rec))).toBe(1);
    expect(rec.err[0]).toContain('run needs a command name');
  });

  it('rejects an unknown subcommand', async () => {
    const rec = recorder();
    const h = harness();
    expect(await main(['bogus'], depsFor(h, rec))).toBe(1);
    expect(rec.err[0]).toContain('unknown command bogus');
  });

  it('requires a subcommand', async () => {
    const rec = recorder();
    const h = harness();
    expect(await main([], depsFor(h, rec))).toBe(1);
    expect(rec.err[0]).toContain('a command is required');
  });

  it('prints the base URL when verbose', async () => {
    const rec = recorder();
    const h = harness();
    expect(await main(['--verbose', 'health'], depsFor(h, rec))).toBe(0);
    expect(rec.err[0]).toContain('base=http://127.0.0.1:8899');
    expect(rec.err[0]).toContain('command=health');
  });

  it('stops an event stream at the requested count', async () => {
    const rec = recorder();
    const h = harness();
    expect(await main(['--count', '2', 'events'], depsFor(h, rec))).toBe(0);
    const events = JSON.parse(rec.out[0] as string) as unknown[];
    expect(events).toHaveLength(2);
    expect(rec.out[0]).toContain('ready');
  });
});

describe('CLI failures', () => {
  it('maps an API error to its exit code', async () => {
    const rec = recorder();
    const h = harness();
    const error = new FakeDreamApiError({
      code: 'kPreprocessFailed',
      number: 2006,
      message: 'bad rows',
      httpStatus: 422,
      exitCode: 5,
    });
    (h.client.commands.run as unknown as { mockRejectedValueOnce(e: unknown): void }).mockRejectedValueOnce(
      error,
    );
    const code = await main(['run', 'train'], depsFor(h, rec));
    expect(code).toBe(5);
    expect(JSON.parse(rec.err[0] as string)).toMatchObject({
      code: 'kPreprocessFailed',
      number: 2006,
      message: 'bad rows',
    });
  });

  it('derives the exit code when the envelope omits it', async () => {
    const rec = recorder();
    const h = harness();
    const error = new FakeDreamApiError({
      code: 'kCancelled',
      number: 2002,
      message: 'stopped',
      httpStatus: 499,
    });
    (h.client.commands.run as unknown as { mockRejectedValueOnce(e: unknown): void }).mockRejectedValueOnce(
      error,
    );
    expect(await main(['run', 'train'], depsFor(h, rec))).toBe(6);
    expect(rec.err[0]).toContain('kCancelled');
  });

  it('reports a plain FakeDreamError with exit code 1', async () => {
    const rec = recorder();
    const h = harness();
    (h.client.system.health as unknown as { mockRejectedValueOnce(e: unknown): void }).mockRejectedValueOnce(
      new FakeDreamError('broken'),
    );
    expect(await main(['health'], depsFor(h, rec))).toBe(1);
    expect(rec.err[0]).toBe('broken');
  });

  it('reports an unexpected error', async () => {
    const rec = recorder();
    const h = harness();
    (h.client.system.health as unknown as { mockRejectedValueOnce(e: unknown): void }).mockRejectedValueOnce(
      'plain string',
    );
    expect(await main(['health'], depsFor(h, rec))).toBe(1);
    expect(rec.err[0]).toBe('plain string');
  });
});

describe('CLI default dependencies', () => {
  it('writes help to the process streams by default', async () => {
    const write = vi.spyOn(process.stdout, 'write').mockImplementation(() => true);
    try {
      expect(await main(['--help'])).toBe(0);
      expect(write).toHaveBeenCalled();
      expect(String(write.mock.calls[0]?.[0])).toContain('usage:');
    } finally {
      write.mockRestore();
    }
  });

  it('writes usage errors to stderr by default', async () => {
    const write = vi.spyOn(process.stderr, 'write').mockImplementation(() => true);
    try {
      expect(await main(['--bogus'])).toBe(2);
      expect(write).toHaveBeenCalled();
    } finally {
      write.mockRestore();
    }
  });
});
