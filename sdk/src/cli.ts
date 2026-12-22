import {
  FakeDreamApiError,
  FakeDreamError,
  FakeDreamValidationError,
  exitCodeForErrorCode,
} from './errors';
import { FakeDreamClient, type FakeDreamClientOptions } from './client';
import { createFakeDreamClient } from './client';
import type { JsonObject } from './types/common';
import { PACKAGE_VERSION } from './constants';

export interface CliIO {
  out(line: string): void;
  err(line: string): void;
}

export interface CliDependencies {
  createClient(options: FakeDreamClientOptions): FakeDreamClient;
  io: CliIO;
}

const USAGE = `fakedream ${PACKAGE_VERSION} - debug client for the FakeDream Python host

usage: fakedream [options] <command> [arguments]

options:
  --base-url <url>        HTTP origin (default: 127.0.0.1:8899)
  --verbose               print the base URL and command to stderr
  -h, --help              show this help

commands:
  health                  GET /v1/health
  version                 GET /v1/version
  commands                GET /v1/commands
  workspaces              GET /v1/workspaces
  run <name>              POST /v1/command; use --args '<json>' and --workspace <name>'
  events                  stream /v1/events; use --count <n> to stop
`;

interface ParsedArguments {
  baseUrl?: string;
  verbose: boolean;
  help: boolean;
  command?: string;
  positionals: string[];
  args: string;
  workspace?: string;
  count: number;
}

interface ProcessStreams {
  stdout: { write(text: string): unknown };
  stderr: { write(text: string): unknown };
}

function defaultIO(): CliIO {
  // The CLI is a Node entry point; the library build has no Node types, so the
  // process object is reached through globalThis instead of the `process` name.
  const runtime = (globalThis as typeof globalThis & { process: ProcessStreams }).process;
  return {
    out: (line) => {
      runtime.stdout.write(`${line}\n`);
    },
    err: (line) => {
      runtime.stderr.write(`${line}\n`);
    },
  };
}

function parse(argv: string[]): ParsedArguments {
  const parsed: ParsedArguments = {
    verbose: false,
    help: false,
    positionals: [],
    args: '',
    count: 0,
  };
  const take = (index: number, flag: string): string => {
    const value = argv[index + 1];
    if (value === undefined) {
      throw new FakeDreamValidationError(`${flag} needs a value`, flag);
    }
    return value;
  };
  for (let index = 0; index < argv.length; index += 1) {
    const token = argv[index] as string;
    if (token === '-h' || token === '--help') {
      parsed.help = true;
    } else if (token === '--verbose') {
      parsed.verbose = true;
    } else if (token === '--base-url') {
      parsed.baseUrl = take(index, '--base-url');
      index += 1;
    } else if (token === '--args') {
      parsed.args = take(index, '--args');
      index += 1;
    } else if (token === '--workspace') {
      parsed.workspace = take(index, '--workspace');
      index += 1;
    } else if (token === '--count') {
      const value = take(index, '--count');
      const count = Number(value);
      if (!Number.isInteger(count) || count < 1) {
        throw new FakeDreamValidationError('--count must be a positive integer', 'count');
      }
      parsed.count = count;
      index += 1;
    } else if (token.startsWith('-')) {
      throw new FakeDreamValidationError(`unknown option ${token}`, token);
    } else if (parsed.command === undefined) {
      parsed.command = token;
    } else {
      parsed.positionals.push(token);
    }
  }
  return parsed;
}

function clientOptions(parsed: ParsedArguments): FakeDreamClientOptions {
  return parsed.baseUrl === undefined ? {} : { baseUrl: parsed.baseUrl };
}

function runArguments(parsed: ParsedArguments): JsonObject {
  let document: unknown = {};
  if (parsed.args !== '') {
    try {
      document = JSON.parse(parsed.args);
    } catch {
      throw new FakeDreamValidationError('--args must be valid JSON', 'args');
    }
  }
  if (typeof document !== 'object' || document === null || Array.isArray(document)) {
    throw new FakeDreamValidationError('--args must be a JSON object', 'args');
  }
  const args = { ...(document as Record<string, unknown>) };
  if (parsed.workspace !== undefined) {
    args.workspace = parsed.workspace;
  }
  return args as JsonObject;
}

function describeError(error: unknown): { text: string; exitCode: number } {
  if (error instanceof FakeDreamApiError) {
    return {
      text: JSON.stringify({
        code: error.code,
        number: error.number,
        message: error.message,
        ...(error.detail === undefined ? {} : { detail: error.detail }),
      }),
      exitCode: error.exitCode ?? exitCodeForErrorCode(error.number),
    };
  }
  if (error instanceof FakeDreamError) {
    return { text: error.message, exitCode: 1 };
  }
  return { text: error instanceof Error ? error.message : String(error), exitCode: 1 };
}

async function execute(
  parsed: ParsedArguments,
  client: FakeDreamClient,
): Promise<unknown> {
  switch (parsed.command) {
    case 'health':
      return client.system.health();
    case 'version':
      return client.system.version();
    case 'commands':
      return client.system.commands();
    case 'workspaces':
      return client.workspaces.list();
    case 'run': {
      const name = parsed.positionals[0];
      if (name === undefined) {
        throw new FakeDreamValidationError('run needs a command name', 'name');
      }
      return client.commands.run(name, runArguments(parsed));
    }
    case 'events': {
      const events: unknown[] = [];
      const controller = new AbortController();
      try {
        for await (const event of client.events.iterate({ signal: controller.signal })) {
          events.push(event);
          if (parsed.count > 0 && events.length >= parsed.count) break;
        }
      } finally {
        controller.abort();
      }
      return events;
    }
    case undefined:
      throw new FakeDreamValidationError('a command is required', 'command');
    default:
      throw new FakeDreamValidationError(`unknown command ${parsed.command}`, 'command');
  }
}

/**
 * The debug CLI.  It owns argument parsing and printing only: every request
 * goes through `FakeDreamClient`, never through `fetch` directly.
 */
export async function main(argv: string[], overrides: Partial<CliDependencies> = {}): Promise<number> {
  const deps: CliDependencies = {
    createClient: overrides.createClient ?? createFakeDreamClient,
    io: overrides.io ?? defaultIO(),
  };
  let parsed: ParsedArguments;
  try {
    parsed = parse(argv);
  } catch (error) {
    const described = describeError(error);
    deps.io.err(described.text);
    deps.io.err(USAGE);
    return 2;
  }
  if (parsed.help) {
    deps.io.out(USAGE);
    return 0;
  }
  let client: FakeDreamClient;
  try {
    const options = clientOptions(parsed);
    client = deps.createClient(options);
  } catch (error) {
    const described = describeError(error);
    deps.io.err(described.text);
    return 2;
  }
  if (parsed.verbose) {
    deps.io.err(`base=${client.baseUrl} command=${parsed.command ?? ''}`);
  }
  try {
    const result = await execute(parsed, client);
    deps.io.out(JSON.stringify(result, null, 2));
    return 0;
  } catch (error) {
    const described = describeError(error);
    deps.io.err(described.text);
    return described.exitCode;
  }
}

export { USAGE };
