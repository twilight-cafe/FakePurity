import { expect, test } from '@playwright/test';
import { connectPython, enterWorkspace } from './support/app';

/** A model response only needs the fields the evaluation table reads. */
function model(hashSeed: string, algorithm: string, createdAt: string) {
  const hash = hashSeed.repeat(64);
  return {
    hash,
    library: 'sklearn',
    algorithm,
    applied_job: '',
    trained_job: '',
    is_best: false,
    committed: false,
    committed_at: null,
    created_at: createdAt,
    search_job: null,
    params: {},
    params_json: '{}',
    metrics: null,
    metrics_json: '{}',
    labels: [],
    file: { name: `${hash}.model`, exists: true, bytes: 1 },
  };
}

test('evaluation orders microsecond timestamps newest first', async ({ page }) => {
  await page.route('**/v1/workspaces/default/models*', async (route) => {
    await route.fulfill({
      json: {
        ok: true,
        data: {
          workspace: 'default',
          has_database: true,
          count: 3,
          committed_count: 0,
          matched: 3,
          offset: 0,
          limit: 200,
          models: [
            model('1', 'zero_fraction', '2026-10-29T21:00:00+08:00'),
            model('2', 'first_microsecond', '2026-10-29T21:00:00.000001+08:00'),
            model('3', 'second_microsecond', '2026-10-29T21:00:00.000002+08:00'),
          ],
        },
      },
    });
  });

  await connectPython(page);
  await enterWorkspace(page);
  await page.getByTestId('flow-evaluate').click();

  // A locale-sensitive comparison drops the punctuation and gets this wrong.
  const rows = page.locator('[data-testid="evaluate-table"] tbody tr.ant-table-row');
  await expect(rows).toHaveCount(3);
  await expect(rows.nth(0)).toContainText('second_microsecond');
  await expect(rows.nth(1)).toContainText('first_microsecond');
  await expect(rows.nth(2)).toContainText('zero_fraction');
});
