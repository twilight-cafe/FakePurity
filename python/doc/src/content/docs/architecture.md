---
title: 架构与目录
description: 模块划分、磁盘布局、阶段阶梯、可复现性与隔离边界。
---

## 1. 进程与边界

- 单进程 HTTP 服务，只监听回环地址；没有登录、没有远程调用。
- 所有写操作都发生在 `fd_data/workspaces/<name>/` 之内，路径由 `Layout` 统一解析：
  拒绝 `..`、绝对路径逃逸、符号链接与保留设备名。
- 工作区名只允许 `[A-Za-z0-9_-]{1,64}`。
- 同一数据根只允许一个进程（`fakedream.lock`，Windows 用 `msvcrt`，POSIX 用 `fcntl`）。

工作区之间不共享数据集、数据库、日志或模型；推理只使用本工作区已提交的模型。

## 2. 模块划分

```text
fakedream/
  __main__.py  cli.py  config.py  errors.py  events.py  hashing.py  times.py
  spec.py                 参数描述：命令、步骤、算法共用一套类型与校验
  core.py                 工作区服务、阶段、任务生命周期、启动恢复
  layout.py               路径安全边界与磁盘布局
  db.py                   SQLite 簿记库（job / model / split / col / script / ...）
  locking.py              跨平台进程锁
  uploads.py              推理输入原始文件名清单
  data/                   读取与类型推断、切分、列映射、滑窗、交接库
  preprocess/             步骤目录、内置步骤、日期特征、Python 沙箱、流水线
  train/                  算法目录、适配器、指标、模型信封、torch 模型
  search/                 搜索空间与七种策略
  infer/                  输入解析、窗口重放、投票、结果写出
  http/                   路由、服务器、只读视图
sandbox_runner.py         用户脚本的子进程运行器（审计钩子在这里）
fd_utils.py               用户脚本可 import 的助手
```

几条调用关系：

- HTTP 层只做协议与路由，业务全部落在 `commands/handlers.py` 和各子包。
- `train` 与 `hyper-search` 共用同一条 `train_one` 路径，所以"搜出来的模型"和"手写参数的模型"
  只要参数一致就是同一个文件。
- `infer` 与预处理共用 `Pipeline` 的步骤定义，训练与推理对同一列的处理不会分叉。

## 3. 磁盘布局

```text
fd_data/
  fakedream.lock                 进程锁
  config/fakedream.json          配置文件（config-set 写这里）
  logs/fakedream.log             服务日志（可轮转）
  workspaces/<name>/
    meta/workspace.json          描述与时间戳
    meta/fakedream.db            簿记库
    meta/scripts/*.py            用户脚本原文（可复现）
    meta/tmp/<job>/              步骤临时空间（启动时清理）
    meta/uploads.json            推理输入的文件名清单
    data/                        原始数据集（只读；同名上传需 overwrite=1）
    preprocessed/handoff.sqlite  唯一结果：train/verify（可选 test）+ meta
    models/<sha256>.model        模型文件
    evaluations/<sha256>.jsonl   训练时写下的逐行预测
    infer/data/<sha256>.csv      推理输入（按内容去重）
    infer/result/<sha256>.csv    推理结果
    log/<job-id>.ndjson          每个任务的日志
```

`fakedream.db` 是**产物的视图**而不是产物本身：模型、结果、交接库都在磁盘上按内容哈希命名，
删除数据库不会丢模型，重建时可以从文件重新推导大部分信息。

## 4. 阶段阶梯

工作区阶段由"最靠后的产物"决定，不需要人工维护状态机：

| 阶段 | 判定 | 下一步 |
| --- | --- | --- |
| `empty` | `data/` 为空 | 上传数据集 |
| `has-data` | 有数据集，没有交接库 | `preprocess` |
| `preprocessed` | 有 `handoff.sqlite` | `train` |
| `trained` | `models/` 非空，但没有已提交模型 | `commit` |
| `committed` | 至少一个 `committed=1` | `infer` |
| `scored` | `infer/result/` 非空 | 继续调整或换数据 |

## 5. 可复现性

- **模型按信封哈希命名**：信封记录算法、参数、列映射、标签词表、原生权重，以及训练时写入
  `meta` 的微秒级 `trained_at` 与唯一 `training_id`。时间与标识参与 SHA-256，因此同样的数据 +
  参数 + 种子再训练一次会得到新的模型文件与数据库行，旧模型不会被覆盖。
- **推理结果同样按内容哈希**：同一输入 + 同一模型 + 同一投票策略 → 同一个 `result_hash`，不重复写文件。
- **切分可复现**：随机切分记录 `seed` 与实际的 `counts`/`ratios`，同种子重跑得到同样的行集合。
- **用户脚本原文入库**：`script` 表保存源码与 `sha256`，交接库里也记录了步骤链，
  推理时可以原样重放。

## 6. 任务与恢复

每个长任务（`preprocess` / `train` / `hyper-search` / `infer`）都会：

1. 在 `job` 表插入一行 `running`，写 `log/<job-id>.ndjson`；
2. 通过事件中心上报 `progress` 与 `log`；
3. 成功时写 `result_json`，失败时写 `error_code` / `error_message`。

进程重启时 `recover()` 会清理 `meta/tmp/*`、`.tmp-*` 残留，并把仍处于 `running` 的任务标记为
`failed` + `kCancelled`（`interrupted`），不会留下永远在跑的任务。

## 7. 线程与并发

- HTTP 服务器是线程池（默认 4 个连接线程），事件流订阅数上限为 `threads − 1`。
- SQLite 每次操作使用短连接，写操作按数据库路径加进程内锁；外部进程由 `fakedream.lock` 排他。
- 推理运行时模型有小型缓存（最多 8 个），避免重复反序列化，也不会无界增长。
