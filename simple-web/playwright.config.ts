import { defineConfig } from '@playwright/test';

// A fresh artifacts folder per run: Playwright clears its output directory, and
// this checkout refuses bulk recursive deletes on an existing tree.
const runStamp = new Date().toISOString().replace(/[:.]/g, '-');

/**
 * The console is exercised the way a person uses it: every step is a real click
 * or a keystroke in the browser, never a direct call to the HTTP API.
 */
export default defineConfig({
  testDir: './tests/e2e',
  fullyParallel: false,
  workers: 1,
  timeout: 300_000,
  expect: { timeout: 20_000 },
  reporter: [['list']],
  // Keep the folder between runs: this checkout forbids bulk recursive deletes.
  preserveOutput: 'always',
  outputDir: `./.e2e-artifacts/${runStamp}`,
  use: {
    baseURL: 'http://127.0.0.1:5173',
    channel: 'chrome',
    viewport: { width: 1440, height: 900 },
    actionTimeout: 30_000,
    // Artifacts stay off: failures already carry Playwright's page snapshot,
    // and this checkout cannot clean multi-megabyte folders automatically.
    trace: 'off',
    screenshot: 'off',
    video: 'off',
  },
  webServer: {
    command: 'npx vite --port 5173',
    url: 'http://127.0.0.1:5173',
    reuseExistingServer: true,
    timeout: 120_000,
  },
  globalSetup: './tests/e2e/global-setup.ts',
  globalTeardown: './tests/e2e/global-teardown.ts',
});
