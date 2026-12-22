# fakedream-sdk

FakeDream 的浏览器优先 TypeScript SDK。它把 FakeDream 本机 HTTP API 封装为类型安全的客户端：
命令通道、工作区、模型、任务、推理、交接库、脚本、超参搜索、上传与 NDJSON 事件流。

- 零运行时依赖，使用标准 `fetch`、`AbortSignal`、`ReadableStream`、`TextDecoder`。
- 同时兼容浏览器与 Node 18+。
- 产出 ESM、CJS 与 `.d.ts`。
- 默认连接 `http://127.0.0.1:8899`。
- 附带浏览器端的大模型流式调用助手，供可解释性页面使用。

## 安装

```bash
npm install fakedream-sdk
```

## 快速开始

```ts
import { createFakeDreamClient } from 'fakedream-sdk';

const client = createFakeDreamClient({
  baseUrl: 'http://127.0.0.1:8899',
  headers: { 'X-Client': 'web' },
});

const health = await client.system.health();
console.log(health.version, health.data_root);

await client.workspaces.create({ name: 'demo', description: 'first run' });

await client.workspaces.upload('demo', {
  target: 'data',
  name: 'prices.csv',
  body: file,
});

await client.commands.preprocess({
  workspace: 'demo',
  source: 'prices.csv',
  label: 'next_day_up',
  steps: [
    { type: 'sort', params: { by: ['date', 'symbol'] } },
    { type: 'window', params: { n: 3 } },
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

await client.commands.train({
  workspace: 'demo',
  library: 'sklearn',
  algorithm: 'logistic_regression',
});

await client.commands.commit({ workspace: 'demo', mode: 'best' });

const result = await client.commands.infer({
  workspace: 'demo',
  table: 'test',
  voting_strategy: 'majority',
});

console.log(result.result_hash, result.row_count);
```

## 客户端配置

```ts
type FakeDreamClientOptions = {
  baseUrl?: string;
  fetch?: typeof fetch;
  headers?: Record<string, string>;
  credentials?: RequestCredentials;
  timeoutMs?: number;
};
```

- `baseUrl` 支持绝对地址与同源相对路径（例如 `/api`），会保留子路径并去掉末尾斜杠。
- `timeoutMs` 默认 `0`（不超时）。训练等长任务建议保持默认，或按请求覆盖。
- 不自动重试、不自动重连事件流；错误会以类型化异常抛出。
- 可以通过 `fetch` 注入自定义实现（测试、代理、拦截器）。

## 系统

```ts
await client.system.health();
await client.system.version();
await client.system.commands();
await client.system.help('infer');
```

`commands()` 返回服务端由命令注册表生成的完整命令描述，包括参数类型、默认值、允许值与
`scope_workspace`。

## 工作区

```ts
await client.workspaces.list();
await client.workspaces.create({ name: 'demo', ifExists: false });
await client.workspaces.get('demo');
await client.workspaces.context('demo');
await client.workspaces.inventory('demo');
await client.workspaces.remove('demo', { force: true });
await client.workspaces.removeFile('demo', { name: 'prices.csv' });
```

上传的请求体就是文件内容本身，不是 multipart：

```ts
await client.workspaces.upload('demo', {
  target: 'data', // data | infer/data | meta/scripts
  name: 'prices.csv',
  body: new Uint8Array([...]),
  overwrite: true,
});
```

`body` 支持 `Blob`、`File`、`ArrayBuffer`、`ArrayBufferView` 与 `string`。超过 64 MiB 会在
客户端直接抛出 `FakeDreamValidationError`。

## 只读视图

```ts
await client.models.list('demo', {
  committed: true,
  algorithm: 'sklearn',
  isBest: false,
  limit: 100,
});

await client.models.evaluation('demo', modelHash, {
  split: 'test',
  page: 1,
  pageSize: 500,
});

// 删除未提交模型（模型文件与逐行评估一起删）
await client.models.remove('demo', modelHash);

await client.jobs.list('demo', { status: 'succeeded' });
await client.jobs.cancel('demo', jobId);
await client.inferences.list('demo');
await client.inferences.rows('demo', resultHash);
await client.data.handoff('demo', { table: 'test' });
await client.data.dataset('demo', { name: 'prices.csv', rows: 200 });
await client.data.history({ workspace: 'demo', startDate: '2024-01-01' });
await client.scripts.list('demo');
await client.search.trials('demo', { jobId });
```

分页统一使用 `offset/limit` 或 `page/pageSize`，两者不能混用；SDK 会提前按端点上限校验。
`models.remove` 只接受未提交模型；已提交模型需要先用 `commit mode=uncommit` 撤回，否则返回 409。

## 命令通道

```ts
await client.commands.run('version', { short: true });
await client.commands.run('config', { key: 'server.port' });
await client.commands.run('config-set', { set: ['logging.level=debug'] });
await client.commands.run('diagnose');

await client.commands.workspace({ action: 'list' });
await client.commands.preprocess({ workspace: 'demo', /* … */ });
await client.commands.train({ workspace: 'demo', /* … */ });
await client.commands.hyperSearch({ workspace: 'demo', /* … */ });
await client.commands.commit({ workspace: 'demo', /* … */ });
await client.commands.infer({ workspace: 'demo', /* … */ });
```

未知参数不会在 SDK 侧被拒绝；服务端会把它放进 `data.warnings[]`。命令成功时返回 `data` 本身，
其中通常带 `text`，长任务还会带 `job_id`、`log_path` 与 `duration_ms`。

## 事件流

`GET /v1/events` 返回 NDJSON。SDK 提供回调与异步迭代两种消费方式。

```ts
const subscription = client.events.subscribe({
  onEvent(event) {
    if (event.event === 'progress') {
      console.log(event.stage, event.current, event.total);
    }
  },
  onError(error) {
    console.error(error);
  },
  onClose() {
    console.log('event stream closed');
  },
});

subscription.close();
```

```ts
for await (const event of client.events.iterate()) {
  if (event.event === 'result') break;
}
```

- 订阅建立后的第一行通常是 `ready`。
- 支持 `progress`、`log`、`heartbeat`、`result`，未知事件会原样作为 `UnknownEvent` 返回。
- 主动关闭或 `AbortSignal` 取消不会触发 `onError`。
- 服务端关闭、网络中断或非法 NDJSON 会触发一次 `onError`，随后关闭。

## 大模型流式调用

可解释性页面需要浏览器直连 OpenAI 兼容服务；这个调用也放在 SDK 里，因此
`simple-web` 仍不直接调用 `fetch`。

```ts
import { chatCompletion } from 'fakedream-sdk';

const answer = await chatCompletion(
  { baseUrl: 'http://127.0.0.1:11434/v1', model: 'llama3.1', temperature: 0.2 },
  [
    { role: 'system', content: '只输出 JSON。' },
    { role: 'user', content: '项目数据：…' },
  ],
  {
    callbacks: {
      onStatus: (message) => console.log(message),
      onText: (delta) => preview.append(delta),
    },
  },
);
```

`chatCompletion` 向 `<baseUrl>/chat/completions` 发送 `stream: true`，解析 SSE
并返回完整文本；服务端忽略 stream、直接返回一个 JSON 文档也可以。若流里只有
`reasoning_content` / `reasoning` 而没有最终 `content`，会回退到推理文本，避免
推理模型返回空答案。失败抛出 `LlmError`，其 `status` 为 HTTP 状态（传输失败为
`0`），`detail` 为响应体。配置由调用方提供，不会发送到 FakeDream 主机。

## 错误处理

```ts
import {
  FakeDreamApiError,
  FakeDreamNetworkError,
  FakeDreamProtocolError,
  FakeDreamTimeoutError,
  FakeDreamValidationError,
} from 'fakedream-sdk';

try {
  await client.workspaces.get('absent');
} catch (error) {
  if (error instanceof FakeDreamApiError) {
    console.error(error.code, error.number, error.httpStatus, error.detail);
    if (error.is('kNotFound')) {
      // 工作区不存在
    }
  }
}
```

- `FakeDreamApiError`：服务端错误信封，保留 `code`、`number`、`httpStatus`、`exitCode`、`detail`。
- `FakeDreamNetworkError`：`fetch` 失败或连接中断。
- `FakeDreamProtocolError`：非 JSON、非标准信封、缺失 `data`、非法 NDJSON。
- `FakeDreamTimeoutError`：SDK 内部超时。
- `FakeDreamValidationError`：SDK 侧参数校验失败。
- 用户主动取消使用原生 `AbortError`，不会被包装。

```ts
const controller = new AbortController();
await client.commands.train(
  { workspace: 'demo', library: 'sklearn', algorithm: 'logistic_regression' },
  { signal: controller.signal, timeoutMs: 0 },
);
```

## 构建与测试

```bash
npm run typecheck
npm run test:coverage
npm run fixtures
npm run check:ratio
npm run build
npm run verify
```

- `vitest` + `@vitest/coverage-v8`，行/语句/函数覆盖率门槛为 100%。
- `src/types/**` 只有类型声明、没有可执行语句，因此不参与运行时覆盖率统计。
- `check:ratio` 强制 `tests/` 全部文件物理行数 ≥ `src/` 全部文件物理行数 × 30。
- `tests/support/fixtures/` 是 `scripts/generate-fixtures.mjs` 生成的真实 API 形状数据
  （220 个模型、180 个任务、120 条推理记录、240 行交接数据等），被分页、筛选、数据完整性与
  视图契约测试直接消费，不是空行或重复断言。
- `build` 同时生成 ESM、CJS 与声明文件。
