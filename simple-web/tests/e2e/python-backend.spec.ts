import { expect, test } from '@playwright/test';
import {
  addAlgorithm,
  addPandasStep,
  addScriptStep,
  addSortStep,
  addStepByName,
  backToWorkspaces,
  connectPython,
  enterWorkspace,
  pick,
  PYTHON_URL,
  runTransform,
  splitCsv,
  uploadFixture,
} from './support/app';

test.describe.configure({ mode: 'serial' });

test('python backend: connect, configure, preprocess, train, evaluate, infer, results', async ({
  page,
}) => {
  await test.step('a host that is not there is reported instead of a blank page', async () => {
    await page.goto('/?backend=http://127.0.0.1:8999');
    await expect(page.getByTestId('backend-error')).toBeVisible();
    await expect(page.getByTestId('backend-retry')).toBeVisible();
  });

  await test.step('connect to the Python server', async () => {
    await connectPython(page);
  });

  await test.step('the settings dialog toggles hyper-parameter search and the flow follows', async () => {
    await page.getByTestId('workspace-settings-default').click();
    const toggle = page.getByTestId('search-toggle');
    await expect(toggle).toHaveAttribute('aria-checked', 'false');
    await toggle.click();
    await page.getByTestId('settings-save').click();
    await expect(page.getByTestId('workspace-grid')).toBeVisible();

    await enterWorkspace(page);
    await expect(page.getByTestId('flow-search')).toBeVisible();
    await expect(page.getByTestId('flow-train')).toHaveCount(0);

    // Back to training: the toggle must work in both directions.
    await backToWorkspaces(page);
    await page.getByTestId('workspace-settings-default').click();
    await page.getByTestId('search-toggle').click();
    await page.getByTestId('settings-save').click();
    await enterWorkspace(page);
    await expect(page.getByTestId('flow-train')).toBeVisible();
    await expect(page.getByTestId('flow-search')).toHaveCount(0);
  });

  await test.step('data page accepts a CSV', async () => {
    await uploadFixture(page);
  });

  await test.step('the single preprocess page cuts the CSV through a split flow', async () => {
    await splitCsv(page);
  });

  await test.step('the flow table mixes builtin, pandas and custom scripts', async () => {
    await expect(page.getByTestId('chain-row-0')).toContainText('split');
    // The splitCsv helper already ran the chain, so the final structure exists.
    await expect(page.getByTestId('preview-structure')).toBeEnabled();

    await addSortStep(page);
    await addScriptStep(page);
    await addStepByName(page, 'dropna');
    await addPandasStep(page, '按条件筛选', 'expression', 'f1 > -999');

    await expect(page.getByTestId('chain-row-0')).toContainText('split');
    await expect(page.getByTestId('chain-row-1')).toContainText('sort');
    await expect(page.getByTestId('chain-row-2')).toContainText('e2e_step');
    await expect(page.getByTestId('chain-row-3')).toContainText('dropna');
    await expect(page.getByTestId('chain-row-4')).toContainText('query');
    // The edited chain has not run yet, so the preview would be stale.
    await expect(page.getByTestId('preview-structure')).toBeDisabled();

    // Drag the sort row below the custom script; order changes in place.
    await page.getByTestId('chain-row-1').dragTo(page.getByTestId('chain-row-2'));
    await expect(page.getByTestId('chain-row-1')).toContainText('e2e_step');
    await expect(page.getByTestId('chain-row-2')).toContainText('sort');

    // Delete a row; the following rows move up into its slot.
    await page.getByLabel('删除 dropna').click();
    await expect(page.getByTestId('chain-row-3')).toContainText('query');
    await expect(page.getByTestId('chain-row-4')).toHaveCount(0);

    await runTransform(page);
    await expect(page.locator('[data-testid="transform-result"]')).toContainText('preprocess');
    await expect(page.getByTestId('preview-structure')).toBeEnabled();
    await page.getByTestId('preview-structure').click();
    await expect(page.getByTestId('structure-modal')).toContainText(
      '最终结构（完成全部预处理项后）',
    );
    await expect(page.getByTestId('structure-modal')).toContainText('train');
    await expect(page.getByTestId('structure-modal')).toContainText('verify');
    await expect(page.getByTestId('structure-modal')).not.toContainText('当前原始表');
    await page.locator('.ant-modal-close').click();
    await expect(page.getByTestId('structure-modal')).toBeHidden();
  });

  await test.step('calendar parts expose their declared choices', async () => {
    await page.getByTestId('add-builtin-step').click();
    const search = page.getByTestId('builtin-search');
    await search.fill('日历');
    await page.getByTestId('builtin-script-date_calendar').click();
    await page.locator('#param-parts').click();
    const dropdown = page.locator('.ant-select-dropdown:not(.ant-select-dropdown-hidden)');
    await expect(dropdown).toContainText('dayofweek');
    await expect(dropdown).toContainText('dayofyear');
    await page.keyboard.press('Escape');
    await page.getByTestId('builtin-step-cancel').click();
    await expect(page.getByTestId('builtin-flow-modal')).toBeHidden();
  });

  await test.step('finance features are grouped by category and subcategory', async () => {
    await page.getByTestId('add-builtin-step').click();
    await page.getByTestId('builtin-category-finance').click();
    await expect(page.getByTestId('builtin-subcategory-price_action')).toBeVisible();
    await expect(page.getByTestId('builtin-subcategory-trend')).toBeVisible();
    // Subcategories are folders: scripts appear only after entering one.
    await expect(page.getByTestId('builtin-script-finance_upper_shadow')).toHaveCount(0);

    await page.getByTestId('builtin-subcategory-price_action').click();
    await expect(page.getByTestId('builtin-script-finance_upper_shadow')).toBeVisible();
    await expect(page.getByTestId('builtin-script-finance_rsi')).toHaveCount(0);

    await page.getByTestId('builtin-back-subcategory').click();
    await page.getByTestId('builtin-subcategory-trend').click();
    await expect(page.getByTestId('builtin-script-finance_return')).toBeVisible();
    await expect(page.getByTestId('builtin-script-finance_upper_shadow')).toHaveCount(0);

    await page.getByTestId('builtin-step-cancel').click();
    await expect(page.getByTestId('builtin-flow-modal')).toBeHidden();
  });

  await test.step('training page: add, edit, delete and train two algorithms', async () => {
    await page.getByTestId('flow-train').click();
    await addAlgorithm(page, 'logistic_regression');
    await addAlgorithm(page, 'random_forest');

    await page.getByLabel('编辑 random_forest').click();
    const trees = page.locator('#param-n_estimators');
    await trees.click();
    await trees.fill('20');
    await page.getByTestId('algorithm-ok').click();
    await expect(page.getByTestId('algorithm-row-1')).toContainText('n_estimators=20');

    await page.getByLabel('删除 random_forest').click();
    await expect(page.getByTestId('algorithm-row-1')).toHaveCount(0);
    await addAlgorithm(page, 'random_forest');
    await expect(page.getByTestId('algorithm-row-1')).toContainText('random_forest');

    await page.getByTestId('train-run').click();
    await expect(page.getByTestId('train-result')).toBeVisible({ timeout: 180_000 });
    await expect(page.getByTestId('train-result')).toContainText('random_forest');
  });

  await test.step('the saved settings survive reopening the workspace', async () => {
    await backToWorkspaces(page);
    await enterWorkspace(page);

    await page.getByTestId('flow-preprocess').click();
    await expect(page.getByTestId('chain-row-0')).toContainText('split');
    await expect(page.getByTestId('chain-row-1')).toContainText('e2e_step');
    await expect(page.getByTestId('chain-row-2')).toContainText('sort');
    await expect(page.getByTestId('chain-row-3')).toContainText('query');
    await expect(page.getByTestId('preprocess-source')).toContainText('pipeline.csv');
    await expect(
      page.getByTestId('preprocess-label').locator('input'),
    ).toHaveValue('label');
    // The completed hand-off survives leaving and re-entering the workspace.
    await expect(page.getByTestId('preview-structure')).toBeEnabled();

    await page.getByTestId('flow-train').click();
    await expect(page.getByTestId('algorithm-row-0')).toContainText('logistic_regression');
    await expect(page.getByTestId('algorithm-row-1')).toContainText('random_forest');
  });

  await test.step('evaluation lists both models with validation metrics', async () => {
    await page.getByTestId('flow-evaluate').click();
    const rows = page.locator('[data-testid="evaluate-table"] tbody tr.ant-table-row');
    await expect(rows).toHaveCount(2);
    await expect(page.getByTestId('evaluate-table')).toContainText('random_forest');
    await expect(page.getByTestId('evaluate-table')).toContainText('logistic_regression');
    // Newest first: random_forest was trained after logistic_regression.
    await expect(rows.first()).toContainText('random_forest');
  });

  await test.step('evaluation commits one model, then every algorithm best', async () => {
    const firstRow = page
      .locator('[data-testid="evaluate-table"] tbody tr.ant-table-row')
      .first();
    await firstRow.getByRole('checkbox').check();
    await page.getByTestId('commit-selected').click();
    await expect(page.getByTestId('committed-tag').first()).toBeVisible();

    // The buttons stay disabled until the first commit has reloaded the table;
    // clicking while they are busy drops the click silently.
    await expect(page.getByTestId('commit-best')).toBeEnabled();
    await page.getByTestId('commit-best').click();
    await expect(page.getByTestId('committed-tag')).toHaveCount(2);

    // Withdraw one committed model, then restore it through the best selector.
    await firstRow.getByRole('checkbox').check();
    await expect(page.getByTestId('uncommit-selected')).toBeEnabled();
    await page.getByTestId('uncommit-selected').click();
    await expect(page.getByTestId('committed-tag')).toHaveCount(1);
    await expect(page.getByTestId('commit-best')).toBeEnabled();
    await page.getByTestId('commit-best').click();
    await expect(page.getByTestId('committed-tag')).toHaveCount(2);
  });

  await test.step('inference runs with a weighted table of saved models', async () => {
    await page.getByTestId('flow-infer').click();
    const modelRows = page.locator('[data-testid="infer-table"] tbody tr.ant-table-row');
    // Only committed models are offered, and they are auto-seeded in the table.
    await expect(modelRows).toHaveCount(2);
    await page.getByTestId('infer-remove-model').first().click();
    await expect(modelRows).toHaveCount(1);
    await page.getByTestId('infer-add-model').click();
    await expect(modelRows).toHaveCount(2);

    const weight = page.getByTestId('infer-weight-0');
    await weight.click();
    await weight.fill('2');

    await page.getByTestId('infer-retrain').click();
    await page.getByTestId('infer-retrain-days').fill('7');
    await expect(page.getByTestId('infer-retrain-include-train')).toBeVisible();
    await expect(page.getByTestId('infer-retrain-include-verify')).toBeVisible();

    await page.getByTestId('infer-run').click();
    await expect(page.getByTestId('infer-result')).toBeVisible({ timeout: 180_000 });
    await expect(page.getByTestId('infer-result')).toContainText('× 2');
    await expect(page.getByTestId('infer-result')).toContainText('行');
    await expect(page.getByTestId('infer-result')).toContainText('滚动重训');

    // Inference streams its stages and per-block progress into the log below.
    const log = page.getByTestId('log-body');
    await expect(log).toContainText('inference: scoring handoff:test');
    await expect(log).toContainText('inference: rolling retraining');
    await expect(log).toContainText(/infer \d+\/\d+/);
  });

  await test.step('results page shows only inference results', async () => {
    await page.getByTestId('flow-results').click();
    await expect(page.getByTestId('results-card')).toBeVisible();
    await expect(page.getByTestId('results-select')).toBeVisible();
    await expect(page.getByTestId('results-detail')).toBeVisible();
    await expect(page.getByTestId('results-detail')).toContainText('参与模型');
    await expect(page.getByTestId('results-metrics')).toBeVisible();
    await expect(page.getByTestId('results-metrics')).toContainText('正确率');
    await expect(page.getByTestId('results-metrics')).toContainText('平衡正确率');
    await expect(page.getByTestId('results-distribution')).toBeVisible();
    await expect(page.getByTestId('results-preview')).toContainText('model_prediction');
    await expect(page.getByText('切分与交接')).toHaveCount(0);
    await expect(page.locator('.ant-card', { hasText: '模型指标' })).toHaveCount(0);
    await expect(page.locator('.ant-card-head-title', { hasText: '超参搜索轨迹' })).toHaveCount(0);
  });

  await test.step('LLM settings stay in the browser and drive the explainability page', async () => {
    let requestBody: {
      model?: string;
      messages?: unknown;
      reasoning_effort?: string;
    } = {};
    const analysis = {
      summary: '工作区整体可用，但验证集与测试集存在差距，模型选择仍有优化空间。',
      sections: [
        {
          title: '模型表现',
          analysis: 'random_forest 是当前验证集表现最好的模型，但训练集与测试集存在差距。',
          data: ['models'],
          severity: 'warning',
        },
        {
          title: '推理概览',
          analysis: '已经产生推理记录，说明训练、提交和推理链路是通的。',
          data: ['inference'],
          severity: 'info',
        },
      ],
      recommendations: ['增加更多超参搜索试验', '关注验证集与测试集的指标差距'],
    };
    await page.route('**/mock-llm/v1/models', async (route) => {
      await route.fulfill({
        status: 200,
        contentType: 'application/json',
        body: JSON.stringify({
          data: [{ id: 'e2e-explainer' }, { id: 'e2e-other' }],
        }),
      });
    });
    let slow = true;
    await page.route('**/mock-llm/v1/chat/completions', async (route) => {
      requestBody = route.request().postDataJSON() as typeof requestBody;
      if (slow) {
        await new Promise((resolve) => setTimeout(resolve, 3000));
      }
      // Braces in a reasoning draft must not hide the final JSON object.
      const content = `中间草稿 {"note":"ignore"}，最终答案：\n${JSON.stringify(analysis)}`;
      const chunk = JSON.stringify({ choices: [{ delta: { content } }] });
      try {
        await route.fulfill({
          status: 200,
          // Deliberately mislabelled: some OpenAI-compatible servers stream
          // SSE while answering with application/json.
          contentType: 'application/json',
          body: `data: ${chunk}\n\ndata: [DONE]\n\n`,
        });
      } catch {
        // The browser aborted the request by clicking "停止分析".
      }
    });

    await page.getByTestId('llm-settings-open').click();
    await page.getByTestId('llm-platform').click();
    await page
      .locator('.ant-select-dropdown:not(.ant-select-dropdown-hidden)')
      .getByTitle('自定义')
      .click();
    await page.getByTestId('llm-base-url').fill('http://127.0.0.1:5173/mock-llm/v1');
    await page.getByTestId('llm-api-key').fill('browser-only-key');
    await expect(page.locator('.ant-modal-content')).toContainText('已获取 2 个模型', {
      timeout: 15_000,
    });
    await pick(page, 'llm-model', 'e2e-explainer');
    await page.getByTestId('llm-reasoning-effort').click();
    await page
      .locator('.ant-select-dropdown:not(.ant-select-dropdown-hidden)')
      .getByTitle('高（high）')
      .click();
    await expect(page.getByTestId('llm-settings-save')).toBeEnabled();
    await page.getByTestId('llm-settings-save').click();
    await expect(page.locator('.ant-modal-content')).toBeHidden();

    // The configuration is browser state: it survives leaving the workspace.
    await backToWorkspaces(page);
    await enterWorkspace(page);
    await page.getByTestId('flow-explain').click();
    await expect(page.getByTestId('explain-start')).toBeVisible();
    await expect(page.getByTestId('explain-block-preprocess')).toHaveCount(0);

    // A running analysis can be interrupted; the request is aborted, not just hidden.
    await page.getByTestId('explain-start').click();
    await expect(page.getByTestId('explain-stop')).toBeVisible();
    await page.getByTestId('explain-stop').click();
    await expect(page.getByTestId('explain-stopped')).toBeVisible({ timeout: 15_000 });
    await expect(page.getByTestId('log-body')).toContainText('分析已停止');
    slow = false;

    await page.getByTestId('explain-start').click();
    await expect(page.getByTestId('explain-result')).toBeVisible({ timeout: 30_000 });
    await expect(page.getByTestId('explain-result')).toContainText('总体结论');
    await expect(page.getByTestId('explain-section-0')).toContainText('模型表现');
    await expect(page.getByTestId('explain-section-0')).toContainText('random_forest');
    await expect(page.getByTestId('explain-section-1')).toContainText('推理概览');
    await expect(page.getByTestId('explain-result')).toContainText('增加更多超参搜索试验');
    await expect(page.getByTestId('log-body')).toContainText('[大模型]');
    await expect(page.getByTestId('log-body')).toContainText('response complete');
    await expect(page.getByTestId('log-body')).toContainText('工作区整体可用');
    expect(requestBody.model).toBe('e2e-explainer');
    expect(requestBody.reasoning_effort).toBe('high');
    expect(JSON.stringify(requestBody.messages)).toContain('random_forest');
  });

  await test.step('AI overwrites the whole training page from a desensitised snapshot', async () => {
    let requestBody: { model?: string; messages?: unknown } = {};
    // Deliberately non-canonical: a config wrapper, numeric strings and a
    // trailing comma.  The page must still validate and apply it.
    const configText = `{
      "config": {
        "algorithms": [
          {"library": "sklearn", "algorithm": "logistic_regression",
           "params": {"C": "0.5", "max_iter": "500", "tol": 0.001}},
          {"library": "sklearn", "algorithm": "random_forest",
           "params": {"n_estimators": "30"}},
        ],
        "reasoning": "训练集规模不大，保留一个线性基线和一个树模型，并提高迭代上限。"
      },
    }`;
    await page.route('**/mock-llm/v1/chat/completions', async (route) => {
      requestBody = route.request().postDataJSON() as typeof requestBody;
      const chunk = JSON.stringify({ choices: [{ delta: { content: configText } }] });
      await route.fulfill({
        status: 200,
        contentType: 'text/event-stream',
        body: `data: ${chunk}\n\ndata: [DONE]\n\n`,
      });
    });

    await page.getByTestId('flow-train').click();
    await expect(page.getByTestId('algorithm-row-0')).toContainText('logistic_regression');
    await page.getByTestId('ai-config-open').click();
    await expect(page.getByTestId('ai-config-scope')).toContainText('只会覆盖当前页的训练配置');
    await page.getByTestId('ai-config-instruction').fill('样本不多，优先稳定收敛');
    await page.getByTestId('ai-config-generate').click();

    await expect(page.getByTestId('ai-config-result')).toBeVisible({ timeout: 30_000 });
    await expect(page.getByTestId('ai-config-result')).toContainText('已覆盖当前页配置');
    await expect(page.getByTestId('ai-config-result')).toContainText('训练集规模不大');

    // The prompt carries the catalogue, real column/label names and a
    // tokenised dataset, but never the uploaded file name or raw cell values.
    const prompt = JSON.stringify(requestBody.messages);
    expect(requestBody.model).toBe('e2e-explainer');
    expect(prompt).toContain('available_algorithms');
    expect(prompt).toContain('logistic_regression');
    expect(prompt).toContain('f2');
    expect(prompt).not.toContain('pipeline.csv');

    await page.getByTestId('ai-config-close').click();
    await expect(page.getByTestId('algorithm-row-0')).toContainText('logistic_regression');
    await expect(page.getByTestId('algorithm-row-1')).toContainText('random_forest');
    await expect(page.getByTestId('algorithm-row-0')).toContainText('C=0.5');

    // The replacement is persisted on the training page itself.
    await backToWorkspaces(page);
    await enterWorkspace(page);
    await page.getByTestId('flow-train').click();
    await expect(page.getByTestId('algorithm-row-0')).toContainText('C=0.5');
    await expect(page.getByTestId('algorithm-row-1')).toContainText('n_estimators=30');
  });

  await test.step('turning search on replaces training with the search page', async () => {
    await backToWorkspaces(page);
    await page.getByTestId('workspace-settings-default').click();
    await page.getByTestId('search-toggle').click();
    await page.getByTestId('settings-save').click();
    await enterWorkspace(page);
    await expect(page.getByTestId('flow-search')).toBeVisible();
    await expect(page.getByTestId('flow-train')).toHaveCount(0);
  });

  await test.step('hyper-parameter search runs from the start button', async () => {
    await page.getByTestId('flow-search').click();
    await page.getByTestId('add-search-algorithm').click();
    await pick(page, 'search-algorithm', 'logistic_regression');
    await page.locator('.ant-modal-content button[role="switch"]').first().click();
    // Discrete choices are editable: only the selected subset is searched.
    await page.getByLabel('搜索 penalty').click();
    await page.getByTestId('search-dimension-penalty').click();
    await page
      .locator('.ant-select-dropdown:not(.ant-select-dropdown-hidden)')
      .getByTitle('elasticnet')
      .click();
    await page
      .locator('.ant-select-dropdown:not(.ant-select-dropdown-hidden)')
      .getByTitle('none')
      .click();
    await page.keyboard.press('Escape');
    await page.getByTestId('search-algorithm-ok').click();
    await expect(page.getByTestId('search-row-0')).toContainText('logistic_regression');
    await expect(page.getByTestId('search-row-0')).toContainText('penalty∈{l2|l1}');

    await page.getByTestId('search-trials-0').click();
    await page.getByTestId('search-trials-0').fill('4');

    // strategy and metric are sent with the run, so an accepted run proves both.
    await page.getByTestId('search-strategy').click();
    await page
      .locator('.ant-select-dropdown:not(.ant-select-dropdown-hidden)')
      .getByTitle('grid')
      .click();
    await expect(page.getByTestId('search-strategy')).toContainText('grid');
    await page.getByTestId('search-metric').click();
    await page
      .locator('.ant-select-dropdown:not(.ant-select-dropdown-hidden)')
      .getByTitle('f1_macro')
      .click();
    await expect(page.getByTestId('search-metric')).toContainText('f1_macro');

    await page.getByTestId('search-start').click();
    await expect(page.getByTestId('search-result-card').first()).toBeVisible({ timeout: 180_000 });
    await expect(page.getByTestId('search-result-card').first()).toContainText('最佳 trial');
  });

  await test.step('a running search can be stopped from its own flow page', async () => {
    // Large per-algorithm budgets keep the first search alive long enough for
    // the stop button to be clicked deterministically.
    await page.getByTestId('add-search-algorithm').click();
    await pick(page, 'search-algorithm', 'random_forest');
    await page.getByTestId('search-algorithm-ok').click();
    await expect(page.getByTestId('search-row-1')).toContainText('random_forest');

    await page.getByTestId('search-trials-0').click();
    await page.getByTestId('search-trials-0').fill('1000');
    await page.getByTestId('search-trials-1').click();
    await page.getByTestId('search-trials-1').fill('900');
    await page.getByTestId('search-start').click();

    const stop = page.getByTestId('search-stop');
    await expect(stop).toBeVisible({ timeout: 30_000 });
    await stop.click();
    await expect(page.getByTestId('search-error')).toBeVisible({ timeout: 60_000 });
    await expect(page.getByTestId('search-stop')).toHaveCount(0, { timeout: 30_000 });
    await expect(page.getByTestId('task-panel')).toHaveCount(0);

    // The search plan is part of the workspace settings too.
    await backToWorkspaces(page);
    await enterWorkspace(page);
    await page.getByTestId('flow-search').click();
    await expect(page.getByTestId('search-row-0')).toContainText('logistic_regression');
    await expect(page.getByTestId('search-trials-0')).toHaveValue('1000');
    await expect(page.getByTestId('search-trials-1')).toHaveValue('900');
    await expect(page.getByTestId('search-strategy')).toContainText('grid');
    await expect(page.getByTestId('search-metric')).toContainText('f1_macro');
  });

  await test.step('AI overwrites the whole search page from a desensitised snapshot', async () => {
    let requestBody: { model?: string; messages?: unknown } = {};
    const config = {
      strategy: 'random',
      trials: 7,
      metric: 'balanced_accuracy',
      seed: 3,
      time_limit_seconds: 0,
      algorithms: [
        {
          library: 'sklearn',
          algorithm: 'logistic_regression',
          trials: 7,
          space: {
            C: { min: 0.01, max: 10, log: true },
            penalty: { choices: ['l2', 'l1'] },
          },
        },
        {
          library: 'sklearn',
          algorithm: 'random_forest',
          trials: 5,
          space: { n_estimators: { min: 20, max: 80, step: 10 } },
        },
      ],
      reasoning: '样本量有限，搜索预算收窄，同时保留线性模型和树模型。',
      warnings: [],
    };
    await page.route('**/mock-llm/v1/chat/completions', async (route) => {
      requestBody = route.request().postDataJSON() as typeof requestBody;
      const chunk = JSON.stringify({ choices: [{ delta: { content: JSON.stringify(config) } }] });
      await route.fulfill({
        status: 200,
        contentType: 'text/event-stream',
        body: `data: ${chunk}\n\ndata: [DONE]\n\n`,
      });
    });

    await page.getByTestId('ai-config-open').click();
    await expect(page.getByTestId('ai-config-scope')).toContainText('只会覆盖当前页的搜索配置');
    await page.getByTestId('ai-config-instruction').fill('收窄搜索空间，避免无效试验');
    await page.getByTestId('ai-config-generate').click();

    await expect(page.getByTestId('ai-config-result')).toBeVisible({ timeout: 30_000 });
    await expect(page.getByTestId('ai-config-result')).toContainText('已覆盖当前页配置');

    const prompt = JSON.stringify(requestBody.messages);
    expect(prompt).toContain('current_search');
    expect(prompt).toContain('f2');
    expect(prompt).not.toContain('pipeline.csv');

    await page.getByTestId('ai-config-close').click();
    await expect(page.getByTestId('search-row-0')).toContainText('C∈[0.01,10]');
    await expect(page.getByTestId('search-row-0')).toContainText('penalty∈{l2|l1}');
    await expect(page.getByTestId('search-row-1')).toContainText('random_forest');
    await expect(page.getByTestId('search-strategy')).toContainText('random');
    await expect(page.getByTestId('search-trials-0')).toHaveValue('7');
    await expect(page.getByTestId('search-trials-1')).toHaveValue('5');
    await expect(page.getByTestId('search-metric')).toContainText('balanced_accuracy');
  });

  await test.step('evaluation lists saved and unsaved models, and deletes the latter', async () => {
    await page.getByTestId('flow-evaluate').click();
    const rows = page.locator('[data-testid="evaluate-table"] tbody tr.ant-table-row');
    await expect(rows.first()).toBeVisible();
    await expect(page.getByText(/个模型（含已提交和未保存/)).toBeVisible();
    // Committed models cannot be deleted; only the unsaved search/training results can.
    await expect(page.getByLabel('已提交模型不能删除').first()).toBeVisible();
    await expect(page.getByTestId('delete-model').first()).toBeVisible();

    const before = await rows.count();
    await page.getByTestId('delete-model').first().click();
    await page.getByTestId('confirm-delete-model').click();
    await expect.poll(async () => rows.count()).toBe(before - 1);
  });

  await test.step('inference offers only committed models after search', async () => {
    await page.getByTestId('flow-infer').click();
    const rows = page.locator('[data-testid="infer-table"] tbody tr.ant-table-row');
    await expect(rows).toHaveCount(2);
    // The table is seeded with every committed model and cannot grow: the
    // search left uncommitted models behind, and those are not offered.
    await expect(page.getByTestId('infer-add-model')).toBeDisabled();
  });

  await test.step('results page stays results-only after search', async () => {
    await page.getByTestId('flow-results').click();
    await expect(page.getByTestId('results-card')).toBeVisible();
    await expect(page.getByTestId('results-select')).toBeVisible();
    await expect(page.getByTestId('results-detail')).toBeVisible();
    await expect(page.locator('.ant-card-head-title', { hasText: '超参搜索轨迹' })).toHaveCount(0);
    await expect(page.locator('.ant-card', { hasText: '模型指标' })).toHaveCount(0);
  });

  await test.step('a workspace can be copied with its data and models', async () => {
    await backToWorkspaces(page);
    await page.getByTestId('workspace-copy-default').click();
    await page.getByTestId('copy-workspace-name').fill('default-copy');
    await page.getByTestId('copy-workspace-description').fill('copied by the e2e suite');
    await page.getByTestId('copy-workspace-ok').click();
    await expect(page.getByTestId('workspace-card-default-copy')).toBeVisible();

    await page.getByTestId('workspace-enter-default-copy').click();
    await page.getByTestId('flow-data').click();
    await expect(page.getByTestId('data-table')).toContainText('pipeline.csv');
    await page.getByTestId('flow-evaluate').click();
    const copiedRows = page.locator('[data-testid="evaluate-table"] tbody tr.ant-table-row');
    await expect(copiedRows.first()).toBeVisible();

    await backToWorkspaces(page);
    await page.getByTestId('workspace-delete-default-copy').click();
    await page.getByTestId('confirm-remove-workspace-default-copy').click();
    await expect(page.getByTestId('workspace-card-default-copy')).toHaveCount(0);
    await enterWorkspace(page);
  });

  await test.step('the data page previews and deletes a dataset', async () => {
    await page.getByTestId('flow-data').click();
    await page.getByTestId('preview-pipeline.csv').click();
    await expect(page.locator('.ant-modal-content')).toContainText('示例取值');
    await expect(page.locator('.ant-modal-content')).toContainText('numeric');
    await page.locator('.ant-modal-close').click();
    await expect(page.locator('.ant-modal-content')).toBeHidden();

    await page.getByTestId('delete-pipeline.csv').click();
    await page.getByTestId('confirm-delete-pipeline.csv').click();
    await expect(page.getByText('pipeline.csv', { exact: true })).toHaveCount(0);
  });

  await test.step('a workspace can be created', async () => {
    await backToWorkspaces(page);
    await page.getByTestId('create-workspace').click();
    await page.getByTestId('new-workspace-name').click();
    await page.getByTestId('new-workspace-name').fill('e2e-temp');
    await page.getByTestId('new-workspace-description').click();
    await page.getByTestId('new-workspace-description').fill('created by the e2e suite');
    await page.getByTestId('create-workspace-ok').click();
    await expect(page.getByTestId('workspace-card-e2e-temp')).toBeVisible();
  });

  await test.step('preprocessing AI fills the chain and previews the final structure', async () => {
    const requests: Array<{ max_tokens?: number; messages?: unknown }> = [];
    const config = {
      source: 'dataset_1',
      label: 'label',
      steps: [
        {
          kind: 'builtin',
          type: 'date_calendar',
          // Legacy spelling accepted by the catalogue alias; multiple values
          // exercise the string-list choices branch rather than a scalar.
          params: { columns: ['date'], parts: ['weekday', 'month'] },
        },
        { kind: 'builtin', type: 'dropna', params: {} },
        { kind: 'builtin', type: 'sort', params: { by: ['date'] } },
        {
          kind: 'builtin',
          type: 'split',
          // The snapshot sends the small value set of `part`, so the AI can
          // map a column split without inventing the values.
          params: {
            split: {
              by: 'column',
              column: 'part',
              assign: { train: 'train', verify: 'verify', test: 'test' },
            },
          },
        },
      ],
      reasoning: '先删除缺失行，按时间排序，再按 part 的取值切分。',
      warnings: [],
    };
    await page.route('**/mock-llm/v1/chat/completions', async (route) => {
      requests.push(
        route.request().postDataJSON() as { max_tokens?: number; messages?: unknown },
      );
      if (requests.length === 1) {
        // Reasoning providers can return an empty content stream; the console
        // must retry with a larger output budget instead of failing outright.
        await route.fulfill({
          status: 200,
          contentType: 'text/event-stream',
          body: 'data: [DONE]\n\n',
        });
        return;
      }
      const chunk = JSON.stringify({
        choices: [{ delta: { content: JSON.stringify(config) } }],
      });
      await route.fulfill({
        status: 200,
        contentType: 'text/event-stream',
        body: `data: ${chunk}\n\ndata: [DONE]\n\n`,
      });
    });

    await page.getByTestId('workspace-enter-e2e-temp').click();
    await uploadFixture(page);
    await page.getByTestId('flow-preprocess').click();
    await expect(page.getByTestId('preprocess-source')).toContainText('pipeline.csv');
    await expect(page.getByTestId('preview-structure')).toBeDisabled();

    await page.getByTestId('ai-config-open').click();
    await expect(page.getByTestId('ai-config-scope')).toContainText('预处理配置');
    await page.getByTestId('ai-config-instruction').fill('先清洗，再随机切分');
    await page.getByTestId('ai-config-generate').click();
    await expect(page.getByTestId('ai-config-result')).toBeVisible({ timeout: 30_000 });
    await expect(page.getByTestId('ai-config-result')).toContainText('已覆盖当前页配置');

    const prompt = JSON.stringify(requests[1]?.messages);
    expect(requests).toHaveLength(2);
    expect(requests[1]?.max_tokens).toBeGreaterThanOrEqual(8192);
    expect(prompt).toContain('available_steps');
    expect(prompt).toContain('current_preprocess');
    expect(prompt).toContain('current_columns');
    // Real column/label names and low-cardinality value sets are sent; raw
    // rows and the values of wide columns still are not.
    expect(prompt).toContain('f1');
    expect(prompt).toContain('nulls_in_sample');
    expect(prompt).toContain('distinct_values');
    expect(prompt).not.toContain('pipeline.csv');
    expect(prompt).not.toContain('2024-03-01');
    expect(prompt).not.toContain('-0.928');

    const user = (
      requests[1]?.messages as Array<{ role: string; content: string }> | undefined
    )?.find((message) => message.role === 'user');
    const content = user?.content ?? '';
    const payload = JSON.parse(content.slice(content.indexOf('\n') + 1)) as {
      project: {
        datasets: Array<{
          id: string;
          columns: Array<{ field: string; distinct_values?: string[] }>;
        }>;
      };
    };
    const fields = (payload.project.datasets[0]?.columns ?? []).map(
      (column) => column.field,
    );
    expect(fields).toEqual(expect.arrayContaining(['date', 'f1', 'part', 'label']));
    expect(
      payload.project.datasets[0]?.columns.find((column) => column.field === 'part')
        ?.distinct_values,
    ).toEqual(['test', 'train', 'verify']);

    await page.getByTestId('ai-config-close').click();
    await expect(page.getByTestId('chain-row-0')).toContainText('date_calendar');
    await expect(page.getByTestId('chain-row-1')).toContainText('dropna');
    await expect(page.getByTestId('chain-row-2')).toContainText('sort');
    await expect(page.getByTestId('chain-row-3')).toContainText('split');
    await expect(page.getByTestId('preview-structure')).toBeDisabled();

    await runTransform(page);
    await expect(page.getByTestId('preview-structure')).toBeEnabled();
    await page.getByTestId('preview-structure').click();
    await expect(page.getByTestId('structure-modal')).toContainText(
      '最终结构（完成全部预处理项后）',
    );
    await expect(page.getByTestId('structure-modal')).toContainText('train');
    await page.locator('.ant-modal-close').click();
    await expect(page.getByTestId('structure-modal')).toBeHidden();
    await backToWorkspaces(page);
  });

  await test.step('the temporary workspace can be deleted', async () => {
    await page.getByTestId('workspace-delete-e2e-temp').click();
    await page.getByTestId('confirm-remove-workspace-e2e-temp').click();
    await expect(page.getByTestId('workspace-card-e2e-temp')).toHaveCount(0);
  });

  await test.step('the home route opens the first flow step instead of a landing page', async () => {
    await page.goto(`/?backend=${encodeURIComponent(PYTHON_URL)}`);
    await expect(page).toHaveURL(/\/workspaces\/default\/data$/);
    await expect(page.getByTestId('flow-data')).toBeVisible();
  });
});
