---
title: 命令参考
description: 10 个命令的参数、响应与行为约定。GET /v1/commands 是它们的机器可读版本。
---

所有命令走同一个入口：

```http
POST /v1/command
Content-Type: application/json

{"command": "train", "args": {"workspace": "demo", "library": "sklearn",
                              "algorithm": "logistic_regression"}}
```

- `command` 必须是命令注册表里的名字（含别名）；不存在回 **400**，不是 501。
- `args` 的键是选项名或位置参数名；类型由[参数描述](/reference/errors/)决定：
  `string` / `integer` / `number` / `boolean` / `string-list` / `json`。
- **声明之外的键不会失败**，而是出现在 `data.warnings[]`，便于前端先于后端演进。
- 标了「工作区」的命令必须带 `"workspace"`。

成功响应：

```json
{"ok": true, "data": {"...": "命令自己的结果", "text": "人可读摘要"}}
```

长任务额外带 `job_id`、`log_path`（工作区相对路径）与 `duration_ms`。

## 命令总览

| 命令 | 工作区 | 作用 |
| --- | --- | --- |
| [`version`](#version) | — | 版本号 |
| [`config`](#config--config-set) / [`config-set`](#config--config-set) | — | 查看 / 写入配置 |
| [`diagnose`](#diagnose) | — | 自检 |
| [`workspace`](#workspace) | — | 工作区 CRUD 与视图 |
| [`preprocess`](#preprocess) | 是 | 切分、变换、滑窗 |
| [`train`](#train) | 是 | 训练一个或多个算法 |
| [`hyper-search`](#hyper-search) | 是 | 超参搜索 |
| [`commit`](#commit) | 是 | 提交或撤回推理时使用的模型 |
| [`infer`](#infer) | 是 | 推理与投票 |

`GET /v1/commands` 返回机器可读的命令表（含类型、默认值、允许值、`scope_workspace`）；
`GET /v1/help?command=infer` 返回人可读帮助。**两者与本文不一致时，以服务为准。**

## version

| 参数 | 类型 | 默认 | 说明 |
| --- | --- | --- | --- |
| `short` | boolean | false | 只回版本号 |

```json
{"ok": true, "data": {"version": "1.0.0", "build": "…", "short": true}}
```

## config / config-set

| 命令 | 参数 | 说明 |
| --- | --- | --- |
| `config` | `key`（位置，可选） | 只查一个键；不带则列出全部 |
| `config-set` | `set`（string-list，必填） | `key=value`，可重复 |

`config` 的每一项是 `{key, value, source, description}`，`source` 为 `default` / `file` /
`environment` / `command-line`；读到了配置文件时列表末尾多一项 `config_file`。

```json
{"command": "config-set", "args": {"set": ["logging.level=debug", "tool.threads=8"]}}
```

写入后就地生效（内存配置会重新加载）。未知键 **404**，越界值 **400**，格式不是 `key=value` 也是 400。
配置项见[配置](/reference/config/)。

## diagnose

别名 `doctor`，无参数。返回 `checks[]`（版本、命令上下文、数据根、工作区目录、服务、事件通道）
与汇总 `ok`。

```json
{"ok": true, "data": {"ok": true,
  "checks": [{"name": "version", "ok": true, "detail": "1.0.0"}, ...]}}
```

## workspace

| 参数 | 类型 | 默认 | 说明 |
| --- | --- | --- | --- |
| `action`（位置） | string | `list` | `create`(`new`) / `list`(`ls`) / `show`(`info`) / `context` / `inventory`(`files`) / `refresh` / `remove`(`rm`/`delete`) |
| `name`（位置） | string | `default` | 工作区名 |
| `description` | string | — | 创建时的描述 |
| `if_exists` | boolean | false | 已存在时「收养」而不是 409（补齐目录，保留原描述） |
| `refresh` | boolean | false | 返回前刷新 `updated_at` |
| `force` | boolean | false | 删除时连内容一起删（默认工作区也需要它） |

返回工作区 context 文档（阶段、计数、目录、可用操作）。`remove` 在内容非空时 **409**，
带 `force=true` 才会真的删除。

## preprocess

| 参数 | 类型 | 默认 | 说明 |
| --- | --- | --- | --- |
| `action` | string | `run` | `run` / `plan` / `catalog` |
| `source` | string | — | `data/` 下的文件名（每次运行都重新读取） |
| `source_table` | string | — | 输入是 SQLite 时读哪张表 |
| `schema` | json | — | 必填列、列类型与是否允许多余列 |
| `on_unknown` | string | `error` | 未知类别/非数字单元格：`error` / `unknown` / `ignore` / `other` |
| `unknown_value` | integer | -1 | `unknown`/`ignore` 使用的编码 |
| `steps` | json | — | **非空**流程链：恰好一个 `split`，`window` 必须在它之前 |
| `label` | string | — | 标签列 |
| `ids` | string-list | — | 保留展示、不做特征的列 |
| `ignored` | string-list | — | 保留在结果、不参与建模的列 |
| `seed` | integer | 0 | 管道种子 |
| `max_rows` | integer | 0 | 最多读多少行（0 = 全部） |
| `delimiter` | string | 按扩展名 | 单字符分隔符 |
| `null_token` | string | — | 文本里表示 NULL 的记号 |
| `kind` | string | — | 强制所有源列的类型 |

```json
{"command": "preprocess", "args": {
  "workspace": "demo", "source": "prices.csv", "label": "next_day_up", "ids": ["symbol"],
  "steps": [
    {"type": "sort", "params": {"by": ["date", "symbol"]}},
    {"type": "window", "params": {"n": 3}},
    {"type": "split", "params": {"split": {
      "by": "column", "column": "part",
      "assign": {"train": "train", "verify": "verify", "test": "test"}}}}]}}
```

响应：`plan` / `job_id` / `stage` / `window` / `seed` / `parts` / `steps` / `tables` /
`handoff` / `columns` / `split` / `scripts`。`plan=true` 时没有 `job_id` 与 `handoff`。
细节见[预处理](/guide/preprocess/)。

## train

| 参数 | 类型 | 默认 | 说明 |
| --- | --- | --- | --- |
| `action` | string | `run` | `run` / `catalog` |
| `library` | string | — | `sklearn` / `lightgbm` / `xgboost` / `torch` |
| `algorithm` | string | — | 如 `logistic_regression`、`gbdt`、`lstm` |
| `params` | json | `{}` | 严格对象：只接受该算法声明的参数 |
| `algorithms` | json | — | 批量：`[{"library":…,"algorithm":…,"params":{…}}]` |
| `seed` | integer | 0 | 随机种子 |
| `threads` | integer | 0 | 0 = 配置里的线程数 |
| `device` | string | `auto` | torch 设备：`auto` / `cpu` / `cuda` |

```json
{"command": "train", "args": {"workspace": "demo", "algorithms": [
  {"library": "sklearn", "algorithm": "logistic_regression"},
  {"library": "torch", "algorithm": "lstm", "params": {"epochs": 40}}]}}
```

响应含 `models[]`（哈希、参数、解析后的参数、三个切分的指标、逐行预测行数、耗时）、
`rows` / `labels` / `seed` / `threads` / `device`。细节见[训练](/guide/train/)。

## hyper-search

| 参数 | 类型 | 默认 | 说明 |
| --- | --- | --- | --- |
| `action` | string | `run` | `run` / `catalog` |
| `library` / `algorithm` | string | — | 与 `train` 相同 |
| `strategy` | string | `random` | `random` / `grid` / `bayesian` / `annealing` / `annealing-multi` / `perpetual-csa` / `quantum-annealing` |
| `space` | json | — | 逐参数覆盖：`min`/`max`/`step`/`log` 或 `choices` |
| `trials` | integer | 20 | 最多拟合多少次 |
| `metric` | string | `balanced_accuracy` | 验证集打分指标（`log_loss` 越小越好） |
| `options` | json | — | 策略参数，入口校验 |
| `time_limit_seconds` | integer | 0 | 到点停止（0 = 不限） |
| `seed` / `threads` / `device` | — | — | 与 `train` 相同 |

响应含 `strategy` / `metric` / `trials` / `space` / `best` / `model` / `history`。
只有获胜模型被标记 `is_best=true`。细节见[超参搜索](/guide/search/)。

## commit

| 参数 | 类型 | 默认 | 说明 |
| --- | --- | --- | --- |
| `mode` | string | `hashes` | `hashes` / `best` / `all` / `filter` / `uncommit` |
| `model_hashes` | string-list | — | `mode=hashes` 或 `mode=uncommit` 时必填 |
| `filter_expression` | string | — | `mode=filter`，如 `test.accuracy > 0.8` |

- `best`：每个算法一个，优先 `is_best`，否则验证集准确率最高者；
- `filter`：表达式为 `<split>.<metric> <op> <number>`，省略 split 时读验证集；
  解析失败 400，没有命中 404；
- 提交是幂等的：重复提交同一批模型不会改变结果。
- `uncommit` 撤回已提交的哈希，返回 `uncommitted` 与剩余 `committed_count`；
  撤回一个已经未提交的模型会返回 409；
- 删除未提交模型是独立的 HTTP 调用 `DELETE /v1/workspaces/:name/models/:hash`，
  会同时删除模型文件与逐行评估；已提交模型返回 409，需先撤回。

```json
{"command": "commit", "args": {"workspace": "demo", "mode": "filter",
                               "filter_expression": "test.f1_macro >= 0.6"}}
```

## infer

| 参数 | 类型 | 默认 | 说明 |
| --- | --- | --- | --- |
| `input_file` | string | — | 绝对路径，必须在本工作区 `data/` 或 `infer/data/` |
| `table` | string | — | `train` / `verify` / `test` |
| `model_hashes` | string-list | — | 缺省 = 本工作区全部已提交模型 |
| `voting_strategy` | string | `single` | `single` / `majority` / `weighted_average` |
| `weights` | json | — | 与模型对齐的数组，或 `{hash: weight}` |
| `teacher_forcing` | boolean | true | 窗口历史用真实标签还是模型自己的预测 |
| `retrain_every_days` | integer | 0 | >0 时打分过程中滚动重训；仅支持带标签的 `table=test` |
| `retrain_include_train` | boolean | true | 每次重训是否纳入训练集历史 |
| `retrain_include_verify` | boolean | true | 每次重训是否纳入验证集历史 |

`input_file` 与 `table` 二选一。响应含 `result_hash` / `input_hash` / `row_count` /
`columns` / `model_hashes` / `weights` / `result_path`；开启滚动重训时还有 `retrain`
（`every_days` / `include_train` / `include_verify` / `date_column` / `blocks`），否则为
`null`。每个日期块只用所选历史与该块之前的 test 行重训，当前块不参与；没有可用历史的块
回退到已提交模型，模型文件本身不改写。细节见[推理与投票](/guide/infer/)。

```json
{"command": "infer", "args": {"workspace": "demo", "table": "test",
                              "voting_strategy": "weighted_average",
                              "weights": {"<hash-a>": 3, "<hash-b>": 1}}}
```

## 命令之外的接口

除命令通道外，还有只读视图、上传、删除与事件流，见 [REST 视图](/reference/rest/)。
