---
title: REST 视图
description: 只读端点、上传、删除、分页、历史查询、事件流与静态托管。
---

除 `POST /v1/command` 之外，其余端点要么只读，要么只做「把字节放进来 / 把工作区删掉」。
它们不会改变模型或数据内容。

## 1. 系统

| 端点 | 内容 |
| --- | --- |
| `GET /v1/health` | 状态、版本、PID、数据根、工作区数、事件订阅数 |
| `GET /v1/version` | `version` / `build` / `major` / `minor` / `patch` |
| `GET /v1/commands` | 机器可读命令表 |
| `GET /v1/help?command=…` | 人可读帮助；未知命令 400 |

## 2. 工作区

| 端点 | 内容 |
| --- | --- |
| `GET /v1/workspaces` | 工作区列表（阶段、计数） |
| `POST /v1/workspaces` | `{name, description?, if_exists?}`，成功 **201**，重名 **409** |
| `GET /v1/workspaces/:name` | 工作区 context（阶段、计数、目录、可用操作） |
| `GET /v1/workspaces/:name/context` | 同上 |
| `GET /v1/workspaces/:name/inventory` | 文件清单、每目录字节数、`blocking_files` |
| `DELETE /v1/workspaces/:name[?force=1]` | 非空 **409**，`force=1` 才连内容删除 |

阶段阶梯：`empty → has-data → preprocessed → trained → committed → scored`。

## 3. 模型与评估

| 端点 | 内容 |
| --- | --- |
| `GET /v1/workspaces/:name/models` | 模型行；过滤 `committed` / `algorithm` / `is_best` |
| `GET /v1/workspaces/:name/models/:hash/evaluation` | 逐行预测；`split` 默认 `test` |
| `DELETE /v1/workspaces/:name/models/:hash` | 删除未提交模型及其评估；已提交模型 **409**，需先撤回 |

`models` 的每个条目带 `hash` / `library` / `algorithm` / `params` / `metrics` / `labels` /
`is_best` / `committed` / `committed_at`，以及 `file.{name,exists,bytes}`。
`committed` / `is_best` 接受 `1/0`、`true/false`、`yes/no`、`on/off`，其他值 **400**。

`evaluation` 返回 `total` / `correct` / `rows[]`（`label` / `predicted` / `correct` /
`confidence`）。模型不存在 404，哈希格式不对 400。

## 4. 任务、推理与交接库

| 端点 | 内容 |
| --- | --- |
| `GET /v1/workspaces/:name/jobs` | 任务行 + 四态计数；`status` 过滤；运行中的行带 `stop_requested` |
| `POST /v1/workspaces/:name/jobs/:job_id/cancel` | 请求停止一个运行中的任务；返回 `stop_requested` 与当前行 |
| `GET /v1/workspaces/:name/inferences` | 推理记录分页（带输入/结果文件是否还在） |
| `GET /v1/workspaces/:name/inferences/:hash` | 结果文件本身的一页：`columns`、文本 `rows`，以及整份文件的 `summary`（预测分布、特征列数、类别数；输入含真实标签时还有正确率、平衡正确率、宏精确率/召回率/F1、MCC、Kappa 和混淆矩阵） |
| `GET /v1/workspaces/:name/handoff` | 交接库某个切分的原始行；`table` 默认 `test` |
| `GET /v1/workspaces/:name/dataset` | 数据集探针：列、类型、前 50 个取值、null 数 |
| `GET /v1/workspaces/:name/scripts` | 已保存脚本（名字、字节、`sha256`） |
| `GET /v1/workspaces/:name/search` | 最近一次（或 `job_id` 指定）的搜索轨迹 |

事件与任务的关系：每个长任务在 `job` 表里有一行，日志在 `log/<job-id>.ndjson`，
`GET /v1/events` 会实时推送同一批事件。

## 5. 历史

```http
GET /v1/history?workspace=demo&start_date=2024-01-01&end_date=2024-01-31&limit=20
```

| 参数 | 说明 |
| --- | --- |
| `workspace` | 必填 |
| `start_date` / `end_date` | 只写日期时含当天整天；带时分秒时按给定时刻闭区间 |
| `offset` / `limit` | 分页；`limit` 最大 100 |
| `page` / `page_size` | 另一种分页写法，不能与 `offset/limit` 混用 |

返回 `items[]`（每行带 `split`）、`total`、`date_field`、`label_field` 与实际的
`start_date` / `end_date`。日期写错 **400**；没有 datetime 列却带日期过滤也是 400。

## 6. 上传

```http
POST /v1/workspaces/:name/files?target=data|infer/data|meta/scripts&name=…&overwrite=1
Content-Type: application/octet-stream

<文件字节>
```

请求体就是文件内容（不是 multipart）。响应字段：

```json
{"workspace": "demo", "target": "data", "name": "prices.csv", "bytes": 254,
 "sha256": "b8b1…", "path": "D:/…/workspaces/demo/data/prices.csv",
 "created": true, "replaced": false}
```

- `data/`：同名文件已存在且没有 `overwrite=1` → **409**；
- `infer/data/`：按内容哈希命名，同样字节上传两次只有一份（`created:false`），原始文件名记录在
  `meta/uploads.json`；
- `meta/scripts/`：只接受 `.py`，同名同样需要 `overwrite=1`；
- 文件名只取 basename，`..`、路径分隔符、保留设备名都被拒绝；
- 请求体上限 **64 MiB**，超出 **429**（`kResourceLimitExceeded`）；更大的文件请直接拷贝到
  `data/` 再读库存。

## 7. 事件流

`GET /v1/events` 返回 **NDJSON**（不是 SSE），一行一个 JSON：

```text
{"event":"ready","protocol":"ndjson/1"}
{"event":"progress","stage":"preprocess","current":1,"total":3}
{"event":"log","level":"info","message":"step 0 'sort' produced 75 row(s)"}
{"event":"result","command":"preprocess","ok":true,"exit_code":0,"data":{…}}
```

| `event` | 说明 |
| --- | --- |
| `ready` | 订阅建立后的第一行 |
| `progress` | `stage` / `current` / `total` / 可选 `message` |
| `log` | 任务日志；用户脚本的 `ctx.log()` 也走这里 |
| `heartbeat` | 空闲超过 `server.heartbeat_seconds`（默认 15s） |
| `result` | 命令结束，带 `command` / `ok` / `data` 或 `error` |

- 新订阅者先收 `ready`，随后**重放**最近 `tool.log_ring_size` 行，再收实时帧；
- 订阅上限是 `server.worker_threads − 1`，再多 **429**；每个订阅者有 1 MiB 有界队列，
  不读的客户端会被回收；
- `HEAD /v1/events` 只回响应头；`server.events_enabled=false` 时 **501**；
- 浏览器要用 `fetch` + `ReadableStream` 按行读，`EventSource` 不适用。

## 8. 静态文件与 CORS

- `--static-root <dir>`：没有匹配到 API 路由的 `GET` / `HEAD` 会从该目录取文件（前端产物）；
  路径解析后必须仍在根目录内，越界直接 404。
- 所有响应带 CORS：`Access-Control-Allow-Origin` 回显请求的 Origin（没有则 `*`），
  允许 `GET, POST, DELETE, OPTIONS`；`OPTIONS` 返回 204。
- 方法不匹配回 **405** 并带 `Allow` 头；未匹配的 `/v1/<typo>` 在没有静态文件时回 404。

## 9. 分页

`offset` / `limit` 与 `page` / `page_size` 两种写法二选一，混用 **400**。各端点的上限不同：

| 端点 | 默认 limit | 最大 limit |
| --- | --- | --- |
| `models` / `jobs` / `inferences` | 100 | 500 |
| `handoff` | 200 | 5000 |
| `dataset` | 200 | 2000（`rows` 参数） |
| `inferences/:hash` | 50 | 5000 |
| `history` | 100 | 100 |
| `search` | 500 | 5000 |
