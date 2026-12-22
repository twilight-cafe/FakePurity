import { spawn } from 'node:child_process';
import { existsSync, mkdirSync, writeFileSync } from 'node:fs';
import { dirname, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';

const here = dirname(fileURLToPath(import.meta.url));
const webRoot = resolve(here, '..', '..');
const repoRoot = resolve(webRoot, '..');
// A fresh data root per run avoids deleting the previous one (this checkout
// refuses bulk recursive deletes) and keeps every run independent.
const dataRoot = resolve(
  webRoot,
  '.e2e-data',
  `python-${new Date().toISOString().replace(/[:.]/g, '-')}`,
);
const pidFile = resolve(webRoot, '.e2e-data', 'server.pid');

const PORT = 8901;
/** `FD_PYTHON` wins so a container or a second checkout can point at its own interpreter. */
const PYTHON = [
  process.env.FD_PYTHON,
  resolve(repoRoot, '.venv/Scripts/python.exe'),
  resolve(repoRoot, '.venv/bin/python'),
]
  .filter((candidate): candidate is string => Boolean(candidate))
  .find((candidate) => existsSync(candidate));

const waitForHealth = async (): Promise<void> => {
  for (let attempt = 0; attempt < 160; attempt += 1) {
    try {
      const response = await fetch(`http://127.0.0.1:${PORT}/v1/health`);
      if (response.ok) {
        return;
      }
    } catch {
      // not listening yet
    }
    await new Promise((done) => setTimeout(done, 250));
  }
  throw new Error(`the Python backend did not answer on port ${PORT}`);
};

/** One backend for the whole run, on a data root that is recreated every time. */
export default async function globalSetup(): Promise<void> {
  if (PYTHON === undefined) {
    throw new Error(
      'no Python interpreter: set FD_PYTHON or create <repo>/.venv with python/requirements.txt',
    );
  }
  mkdirSync(dataRoot, { recursive: true });
  const child = spawn(
    PYTHON,
    [
      '-m',
      'fakedream',
      '--port',
      String(PORT),
      '--data-root',
      dataRoot,
      '--no-log-file',
      '--serve-for',
      '1800000',
    ],
    { cwd: resolve(repoRoot, 'python'), stdio: 'ignore' },
  );
  writeFileSync(pidFile, String(child.pid ?? ''));
  await waitForHealth();
  process.env.FD_E2E_PYTHON_URL = `http://127.0.0.1:${PORT}`;
}
