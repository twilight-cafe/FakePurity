import { expect, type Page } from '@playwright/test';
import { dirname, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';

const here = dirname(fileURLToPath(import.meta.url));

export const PYTHON_URL = 'http://127.0.0.1:8901';
export const FIXTURE = resolve(here, '../../support/fixtures/pipeline.csv');

/** Every interaction below is a click or a keystroke on a rendered control. */
export async function connectPython(page: Page, baseUrl = PYTHON_URL): Promise<void> {
  // No connection form: `?backend=` tells the console which host to open, and
  // the launcher passes exactly this parameter.
  await page.goto(`/workspaces?backend=${encodeURIComponent(baseUrl)}`);
  await expect(page.getByTestId('workspace-grid')).toBeVisible();
}

export async function enterWorkspace(page: Page, name = 'default'): Promise<void> {
  await page.getByTestId(`workspace-enter-${name}`).click();
  await expect(page.getByTestId('flow-data')).toBeVisible();
}

export async function backToWorkspaces(page: Page): Promise<void> {
  // SPA navigation can detach the header button while Playwright is clicking it.
  // The grid assertion below still proves where we ended up.
  try {
    await page.getByTestId('back-to-workspaces').click({ timeout: 5_000 });
  } catch {
    // The click may already have navigated before React replaced the header.
  }
  await expect(page.getByTestId('workspace-grid')).toBeVisible();
}

/** antd Select: click the control, type to filter, Enter picks the first match. */
export async function pick(page: Page, testId: string, text: string): Promise<void> {
  await page.getByTestId(testId).click();
  await page.keyboard.type(text);
  await page.keyboard.press('Enter');
}

export async function uploadFixture(page: Page): Promise<void> {
  const chooser = page.waitForEvent('filechooser');
  await page.getByTestId('upload-csv').click();
  await (await chooser).setFiles(FIXTURE);
  await expect(page.getByTestId('data-table')).toContainText('pipeline.csv');
}

export async function splitCsv(page: Page): Promise<void> {
  await page.getByTestId('flow-preprocess').click();
  await expect(page.getByTestId('preprocess-source')).toBeVisible();
  await expect(page.getByTestId('preprocess-label')).toBeVisible();

  // The label is filled from the CSV probe; make it explicit so the split flow
  // has its target even when the fixture header changes.
  const label = page.getByTestId('preprocess-label').locator('input');
  await label.click();
  await label.fill('');
  await page.keyboard.type('label');
  await page.keyboard.press('Enter');

  // The split is an ordinary flow in the chain, next to the built-ins.  Its
  // structured editor picks the method and the split column from dropdowns.
  await addBuiltinScript(page, 'split', 'split');
  await page.getByTestId('split-method').click();
  await page
    .locator('.ant-select-dropdown:not(.ant-select-dropdown-hidden)')
    .getByTitle('按列取值')
    .click();
  await expect(page.getByTestId('split-column')).toBeVisible();
  await pick(page, 'split-column', 'part');
  await expect(page.locator('.ant-modal-content')).toContainText('取值映射');

  // Switching to a random split drops the split column and assignments; they
  // are not read nor carried into the request.
  await page.getByTestId('split-method').click();
  await page
    .locator('.ant-select-dropdown:not(.ant-select-dropdown-hidden)')
    .getByTitle('按比例随机')
    .click();
  await expect(page.getByTestId('split-column')).toHaveCount(0);
  await expect(page.locator('.ant-modal-content')).not.toContainText('取值映射');
  await page.getByTestId('builtin-step-ok').click();
  await expect(page.getByTestId('chain-row-0')).toContainText('split');
  await expect(page.getByTestId('chain-row-0')).not.toContainText('column');

  await page.getByTestId('transform-run').click();
  await expect(page.getByTestId('transform-result')).toBeVisible({ timeout: 120_000 });
  await expect(page.getByTestId('transform-result')).toContainText('split');
  await expect(page.getByTestId('log-body')).toContainText('preprocess');
}

/** Adds the builtin `sort` step through the searchable picker, `by=date`. */
export async function addSortStep(page: Page): Promise<void> {
  await page.getByTestId('add-builtin-step').click();
  const search = page.getByTestId('builtin-search');
  await search.click();
  await search.fill('排序');
  await expect(page.getByTestId('builtin-script-sort')).toBeVisible();
  await page.getByTestId('builtin-script-sort').click();
  const by = page.locator('#param-by');
  await by.click();
  await by.fill('date');
  await by.press('Enter');
  await page.keyboard.press('Escape');
  await page.getByTestId('builtin-step-ok').click();
}

export async function addScriptStep(page: Page): Promise<void> {
  await page.getByTestId('add-script-step').click();
  await page.getByTestId('script-name').click();
  await page.getByTestId('script-name').fill('e2e_step');
  await page.getByTestId('script-step-ok').click();
}

async function addBuiltinScript(page: Page, category: string, name: string): Promise<void> {
  await page.getByTestId('add-builtin-step').click();
  await page.getByTestId(`builtin-category-${category}`).click();
  await page.getByTestId(`builtin-script-${name}`).click();
}

export async function addStepByName(page: Page, name: string): Promise<void> {
  const category = name === 'split' ? 'split' : 'rows';
  await addBuiltinScript(page, category, name);
  await page.getByTestId('builtin-step-ok').click();
}

/** Adds a pandas operation through the same built-in picker. */
export async function addPandasStep(
  page: Page,
  _title: string,
  param: string,
  value: string,
): Promise<void> {
  await addBuiltinScript(page, 'rows', 'query');
  await page.locator(`#param-${param}`).fill(value);
  await page.getByTestId('builtin-step-ok').click();
}

export async function addAlgorithm(page: Page, algorithm?: string): Promise<void> {
  await page.getByTestId('add-algorithm').click();
  if (algorithm !== undefined) {
    await pick(page, 'train-algorithm', algorithm);
  }
  await page.getByTestId('algorithm-ok').click();
}

export async function runTransform(page: Page): Promise<void> {
  await page.getByTestId('transform-run').click();
  await expect(page.getByTestId('transform-result')).toBeVisible({ timeout: 120_000 });
}
