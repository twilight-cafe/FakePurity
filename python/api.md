# FakeDream HTTP API v1.0.0

> **唯一事实来源是服务本身**：`GET /v1/commands` 由命令注册表直接生成（命令名、摘要、位置参数、选项、
> 类型、允许值、`scope_workspace`），`GET /v1/help` 给出人可读文本。本文件是它们的文字版；
> 出现分歧时以 `GET /v1/commands` 为准。
>
> 相邻文档：`README.md`（安装、运行、架构与测试）。

---

## 1. 设计原则

1. **单机、单租户、只监听回环**：只接受 `127.0.0.1` / `::1` / `localhost`，无登录、无远程调用。
2. **一切能力都在 HTTP 上**：进程没有子命令，统一入口 `POST /v1/command`，其余为只读视图与上传。
3. **产物按内容哈希命名**：模型、推理输入、推理结果都以 SHA-256 命名。推理输入与结果同样内容
   重跑一次是空操作；模型信封记录训练时间与唯一训练标识，所以重复训练会生成新模型，不覆盖旧模型。
4. **工作区彼此隔离**：只有一个合法通道可以跨工作区 —— 预处理热身/推理时**借入单行模型**，
   除此之外不读取任何其它工作区的内容。
5. **不编造数字**：视图要么给出真实计数，要么明确标记"还没有"（`has_database` / `has_handoff`）。

---

## 2. 启动

```bash
python -m fakedream [选项]

  -H, --host <address>     监听地址（127.0.0.1 / ::1 / localhost）
  -p, --port <number>      端口，默认 8899；0 表示由系统分配（实际端口见启动横幅）
  -t, --threads <number>   连接线程数，默认 4（其中至少 1 个留给普通请求，事件流最多 threads-1 个订阅）
      --static-root <path> 在没有匹配的 API 路由时，从该目录提供静态文件（前端产物）
  -a, --access-log         每个请求记一条访问日志
      --print              打印生效配置（JSON）后退出，不监听
      --data-root <path>   fd_data 的位置，默认是项目根目录下的 fd_data/
      --config <path>      配置文件（必须已存在）
      --log-level <level>  trace|debug|info|warning|error|critical|off
      --no-log-file        不写 logs/fakedream.log
      --serve-for <ms>     到点自行退出（脚本与进程测试用）
  -h, --help               帮助
  -v, --version            版本
```

启动成功后在 **stdout** 打印一行 JSON 横幅（便于脚本取端口）：

```json
{"event":"ready","host":"127.0.0.1","port":8899,"data_root":"D:/…/fd_data","pid":1234,"version":"1.0.0"}
```

- 同一数据根只允许一个进程：`fd_data/fakedream.lock` 由操作系统加锁，第二个进程启动即失败（退出码 3）。
- 传入命令名会被拒绝：`error: unexpected argument 'serve'; this build has no commands`（退出码 2）。
- 非回环地址拒绝启动（退出码 2）。

### 2.1 配置分层

`默认 → 配置文件 → 环境变量 FAKEDREAM_* → 命令行`，`config-set` 把值写回被读取的那个文件，
写进去的值一定能被读回来。

| 键 | 默认 | 说明 |
| --- | --- | --- |
| `logging.level` | `info` | 日志级别 |
| `logging.console` / `logging.file` | `true` / `true` | 是否输出到 stderr / 文件 |
| `logging.max_file_bytes` / `logging.max_files` | 10485760 / 5 | 轮转阈值与保留个数 |
| `server.host` / `server.port` | `127.0.0.1` / 8899 | 监听地址与端口 |
| `server.worker_threads` | 4 | 连接线程数 |
| `server.static_root` | 空 | 静态目录 |
| `server.events_enabled` | `true` | 是否接事件中心（关闭时 `/v1/events` 返回 501） |
| `server.heartbeat_seconds` | 15 | 事件流空闲保活间隔 |
| `tool.threads` | 0 | 0 = CPU 核数 |
| `tool.log_ring_size` | 200 | 事件重放行数 |
| `train.device` | `auto` | torch 设备：auto/cpu/cuda |
| `sandbox.timeout_seconds` | 60 | 单个用户脚本的墙钟上限 |
| `data_root` | 空 | 数据根；命令行与环境变量优先 |

---

## 3. 数据目录

```
fd_data/
  fakedream.lock  config/fakedream.json  logs/fakedream.log
  workspaces/<name>/
    meta/workspace.json         工作区描述与创建时间
    meta/settings.json          工作区设置（客户端写、服务端原样保存；可不存在）
    meta/fakedream.db           簿记库：job / model / col / script / split / inference / search_trial
    meta/scripts/*.py          用户预处理脚本（保留原文，可复现）
    meta/tmp/<job>/             步骤临时空间（启动时清理）
    data/                       你的数据集（只读；同名上传不加 overwrite 会 409）
    preprocessed/handoff.sqlite 唯一结果：train/verify（可选 test）+ meta
                                （旧版本留下的 split.json / staged.sqlite 会被删除）
    models/<sha256>.model       模型文件（JSON 信封 + 原生载荷）
    evaluations/<sha256>.jsonl  训练时写下的逐行预测
    infer/data/<sha256>.csv     推理输入（按内容哈希去重）
    infer/result/<sha256>.csv   推理结果（输入全列 + model_prediction）
    log/<job-id>.ndjson         每个任务的日志
```

工作区名只允许 `[A-Za-z0-9_-]{1,64}`，拒绝路径穿越、保留设备名与结尾的点/空格。

---

## 4. 错误信封与状态码

失败响应永远是 JSON，`code` 是符号名、`number` 是数值；命令通道额外带 `exit_code`。

```json
{"ok": false,
 "error": {"code": "kConflict", "number": 1002,
           "message": "workspace 'demo' already exists",
           "detail": "D:/…/fd_data/workspaces/demo"},
 "exit_code": 3}
```

非命令路由（参数/路由/静态文件）没有 `exit_code`：

```json
{"ok": false,
 "error": {"code": "kNotFound", "number": 1001,
           "message": "workspace 'absent' does not exist",
           "detail": "create it first, or list the workspaces with GET /v1/workspaces"}}
```

| `code` | `number` | HTTP | `exit_code` |
| --- | --- | --- | --- |
| `kInvalidArgument` | 1000 | 400 | 2 |
| `kNotFound` | 1001 | 404 | 3 |
| `kConflict` | 1002 | 409 | 3 |
| `kParseError` | 1003 | 400 | 2 |
| `kIoError` | 1004 | 500 | 4 |
| `kDatabaseError` | 1005 | 500 | 4 |
| `kAlgorithmUnavailable` | 2000 | 500 | 5 |
| `kTrainingFailed` | 2001 | 500 | 5 |
| `kCancelled` | 2002 | 500 | 6 |
| `kModelLoadFailed` | 2003 | 500 | 5 |
| `kInferenceFailed` | 2004 | 500 | 5 |
| `kNotImplemented` | 2005 | 501 | 5 |
| `kPreprocessFailed` | 2006 | 500 | 5 |
| `kResourceLimitExceeded` | 3000 | 429 | 5 |
| `kInternal` | 5000 | 500 | 5 |

`kPreprocessFailed` 表示**数据不可用**（值不在声明的域里、切分出现空集之类），与"请求不合法"的
`kInvalidArgument` 区分开。数值是 API 的一部分，不得重编号。

方法不匹配回 **405** 并带 `Allow` 头；未匹配的 `/v1/<typo>` 在没有前端产物时回 404。

---

## 5. 命令通道

### 5.1 请求

```json
{"command": "train",
 "args": {"workspace": "demo", "library": "sklearn", "algorithm": "logistic_regression"}}
```

- `command` 必须是 `GET /v1/commands` 里列出的名字（含别名），否则 400。
- `args` 的键 = 选项名或位置参数名：`--train_file` 写 `"train_file"`，位置参数按名字绑定。
- 类型由命令描述决定：`string` / `integer` / `number` / `boolean` / `string-list`（JSON 数组）/
  `json`（任意文档）。
- **声明之外的键不会让请求失败**，而是出现在 `data.warnings[]`，方便前端先于后端演进。
- 值为 `null` 的键等价于**没有提供**：取默认值，不会变成字符串 `"None"`。
- `scope_workspace: true` 的命令（`settings`、`preprocess`、`train`、`hyper-search`、`commit`、`infer`）
  **必须**带 `"workspace"`。
- 不存在的命令回 400，不是 501。

### 5.2 成功

```json
{"ok": true, "data": { …命令自己的结果…, "text": "人可读摘要" }}
```

长任务的结果含 `job_id`、`log_path`（工作区相对路径）与 `duration_ms`。

---

## 6. 命令参考

### 6.1 `version`

| 参数 | 类型 | 说明 |
| --- | --- | --- |
| `short` | boolean | 只回版本号 |

### 6.2 `config` / `config-set`

| 命令 | 参数 | 说明 |
| --- | --- | --- |
| `config` | `key`（位置，可选） | 只查一个键；不带则列出全部 |
| `config-set` | `set`（string-list，必填） | `key=value`，可重复 |

`config` 的 `data.entries[]` 每项是 `{key, value, source, description}`，`source` 为
`default` / `file` / `environment` / `command-line`；读到配置文件时列表末尾多一项 `config_file`。
`config-set` 写入后**立即生效**（内存里的配置会被重新加载）。未知键 404，越界值 400。

### 6.3 `diagnose`（别名 `doctor`）

无参数。`data.checks[]` 每项 `{name, ok, detail}`，覆盖版本、命令上下文、数据根、工作区目录、
工作区服务、事件通道；`data.ok` 是汇总。

### 6.4 `workspace`

| 参数 | 类型 | 默认 | 说明 |
| --- | --- | --- | --- |
| `action`（位置） | string | `list` | `create`(`new`) / `list`(`ls`) / `show`(`info`) / `context` / `inventory`(`files`) / `refresh` / `remove`(`rm`/`delete`) |
| `name`（位置） | string | `default` | 工作区名 |
| `description` | string | — | 建工作区时的描述 |
| `if_exists` | boolean | false | 已存在时"收养"而不是 409（补齐目录，保留原描述） |
| `refresh` | boolean | false | 取 context 前刷新 `updated_at` |
| `force` | boolean | false | 删除时连内容一起删（默认工作区也需要它） |

返回的是工作区 context 文档（见 §10.1）。

### 6.5 `preprocess`

把一个上传的数据集跑过一条 Python 流程链。`run` 每次都从原始文件重新读取，执行 `steps` 后
由切分流程输出 train/verify（可选 test），并原子替换 `handoff.sqlite`；`plan` 只算不写；
`catalog` 返回分类后的流程目录。旧的 `action=split` / `action=transform` 已移除。

数据源支持 CSV/TSV/TXT、SQLite、JSON/JSONL/NDJSON 与 Parquet；Parquet 需要宿主
安装 `pyarrow` 或 `fastparquet`。`catalog` 在已有交接库时还会返回版本化的 `pipeline`
文档（种子、窗口、schema、未知值策略与每个流程的拟合状态）。

| 参数 | 类型 | 默认 | 说明 |
| --- | --- | --- | --- |
| `action` | string | `run` | `run` / `plan` / `catalog` |
| `source` | string | — | `data/` 下的文件名，禁止越界；每次运行都重新读取 |
| `source_table` | string | — | 数据集是 SQLite 时读哪张表（多于一张且没给就是 400） |
| `schema` | json | — | `{"required":[…],"kinds":{…},"allow_extra":true}`：必填列、列类型与是否允许多余列；`required` 与 `kinds` 都为空时视为无契约 |
| `on_unknown` | string | `error` | 未知类别/非数字单元格：`error` / `unknown` / `ignore` / `other` |
| `unknown_value` | integer | -1 | `on_unknown=unknown/ignore` 使用的编码 |
| `steps` | json | — | **非空**流程链：恰好一个 `split`；`window` 与 `rolling_rank` 必须在 `split` 之前 |
| `label` | string | — | 标签列；窗口流程会保留这一列，因此有窗口时必填 |
| `ids` | string-list | — | `role=id` 的列（保留显示，不做特征） |
| `ignored` | string-list | — | `role=ignored` 的列 |
| `seed` | integer | 0 | 管道种子，按实际生效值记录 |
| `max_rows` | integer | 0 | 最多读多少行（0 = 全部） |
| `delimiter` | string | 按扩展名 | 单字符分隔符（`.tsv`/`.tab` 默认制表符）；引号、换行与 NUL 不能作分隔符 |
| `null_token` | string | — | 文本里表示 NULL 的记号；不设置时空字段是空字符串 |
| `kind` | string | — | 强制所有源列的类型：`numeric`/`category`/`boolean`/`datetime`/`text` |

```json
{"command":"preprocess","args":{
  "workspace":"demo","source":"prices.csv","label":"next_day_up","ids":["symbol"],
  "steps":[
    {"type":"sort","params":{"by":["date","symbol"]}},
    {"type":"window","params":{"n":3}},
    {"type":"split","params":{"split":{"by":"column","column":"part",
      "assign":{"train":"train","verify":"verify","test":"test"}}}}]}}
```

响应字段（`plan:true` 时没有 `job_id` 与 `handoff`，其余相同）：

| 字段 | 内容 |
| --- | --- |
| `plan` / `job_id` / `stage` | 是否 dry run；任务 id；阶段名（固定 `preprocessed`） |
| `window` / `seed` | 本次生效的窗口大小与种子 |
| `parts` | 源文件：文件、表名、行数、列（名 + 类型）、`sha256` |
| `steps` | 每个流程：`index` / `type` / `name` / `outputs` / `notes` / `rows_before` / `rows_produced` / `per_split` / `duration_ms`；切分流程额外带 `split` |
| `tables` | 实际输出的 train/verify（可选 test）各自的行数与列名 |
| `handoff` | 交接库路径、文件 `sha256`（含 job 元数据，跨运行会变）、字节数、表名 |
| `columns` | 训练/推理共用的唯一列映射：`ordinal` / `name` / `role` / `kind` / `encoding` / `params` / `base_name` / `window_position` |
| `split` | 实际切分（比例是实际结果而不是请求值） |
| `scripts` | 每个流程的 `type` / `name` / `script_hash` / `source_name` / `fit_on` |

### 6.6 `train`

| 参数 | 类型 | 默认 | 说明 |
| --- | --- | --- | --- |
| `action` | string | `run` | `run` / `catalog` |
| `library` | string | — | `sklearn` / `lightgbm` / `xgboost` / `torch` |
| `algorithm` | string | — | 如 `logistic_regression`、`gbdt`、`lstm` |
| `params` | json | `{}` | **严格**对象：只接受该算法声明的参数 |
| `algorithms` | json | — | 批量形式：`[{"library":…,"algorithm":…,"params":{…}}]`，一次训练多个 |
| `seed` | integer | 0 | 随机种子 |
| `threads` | integer | 0 | 0 = 配置里的线程数 |
| `device` | string | `auto` | torch 设备：`auto` / `cpu` / `cuda` |

```json
{"command":"train","args":{"workspace":"demo","library":"sklearn","algorithm":"logistic_regression","seed":1}}
```

```json
{"ok":true,"data":{
  "stage":"trained","applied_job":"20261020T101500-preprocess-ab12","trained_job":"20261020T101530-train-cd34",
  "seed":1,"threads":24,"device":"cpu",
  "rows":{"train":45,"verify":15,"test":15},"labels":["down","up"],
  "models":[{"hash":"5c3cd920…","library":"sklearn","algorithm":"logistic_regression",
             "path":"D:\\…\\models\\5c3cd920….model","format":"fakedream-model/2","bytes":848,
             "params":{…},"resolved":{"seed":1,"threads":24,"device":"cpu","parameters":{…}},
             "features":3,
             "metrics":{"train":{…},"verify":{…},"test":{…},"labels":["down","up"]},
             "duration_ms":31}],
  "text":"…"}}
```

要点：

- **三个切分都有指标**：`rows` / `accuracy` / `balanced_accuracy` / `precision_macro` /
  `recall_macro` / `f1_macro` / `f1_weighted` / `log_loss` / `roc_auc_ovr` / `mcc` / `kappa` /
  `confusion_matrix`（行=真实、列=预测）。指标由 FakeDream 自己算，类别顺序就是 `labels`。
- 逐行预测写进 `evaluations/<hash>.jsonl`（三个切分每行一条），报告页读的就是它。
- `model.hash` 是模型文件内容的 SHA-256。信封 `meta` 里的微秒级 `trained_at` 与唯一
  `training_id` 参与哈希，所以同样的数据 + 参数 + 种子再训练一次会得到新的哈希与新的 `model` 行，
  不会覆盖旧模型；超参搜索的每个 trial 也会写出各自的模型文件。
- 标签词表是三个切分的并集；**训练集缺少某个类别会明确报错**，评估集出现训练没见过的取值也会报错，
  不会静默编码成 0。
- **每一行都必须有标签**：某个切分里出现空标签会直接拒绝训练并报出行数，而不是把空值当成一个叫
  `nan` 的类别；请在预处理里用 `filter` / `dropna` / `fill_missing` 处理掉这些行。

### 6.7 `hyper-search`

| 参数 | 类型 | 默认 | 说明 |
| --- | --- | --- | --- |
| `action` | string | `run` | `run` / `catalog` |
| `library` / `algorithm` | string | — | 与 `train` 相同 |
| `strategy` | string | `random` | `random` / `grid` / `bayesian` / `annealing` / `annealing-multi` / `perpetual-csa` / `quantum-annealing` |
| `space` | json | — | 逐参数覆盖：`{"min":…,"max":…,"step":…,"log":true}` 或 `{"choices":[…]}` |
| `trials` | integer | 20 | 模型拟合次数（预算） |
| `metric` | string | `balanced_accuracy` | 用**验证集**上的哪个指标打分（`log_loss` 越小越好） |
| `options` | json | — | 策略参数：`t0` / `tmin` / `cooling` / `chains` / `reheat` / `coupling` / `radius_min` / `radius_max` / `gamma` / `gamma_min` / `tunneling`；类型与范围在入口校验（`cooling∈(0,1]`、`tunneling∈(0,1]`、`chains≥1`、`gamma_min≤gamma`…），写错是 400 而不是 500 |
| `time_limit_seconds` | integer | 0 | 到点停止（0 = 不限） |
| `seed` / `threads` / `device` | — | — | 与 `train` 相同 |

```json
{"command":"hyper-search","args":{
  "workspace":"demo","library":"lightgbm","algorithm":"gbdt",
  "strategy":"perpetual-csa","trials":12,
  "space":{"n_estimators":{"min":50,"max":400,"step":50},
           "learning_rate":{"min":0.01,"max":0.3,"log":true}}}}
```

响应含 `strategy` / `metric` / `trials` / `space.dimensions` / `best{trial,score,params}` /
`model{hash,params,metrics,is_best:true}` / `history[]`（每次试验的得分与参数）。
**只有获胜模型被保留**，并标记 `is_best=true`。

### 6.8 `commit`

| 参数 | 类型 | 默认 | 说明 |
| --- | --- | --- | --- |
| `mode` | string | `hashes` | `hashes` / `best`（每个算法的最佳）/ `all` / `filter` / `uncommit`（撤回） |
| `model_hashes` | string-list | — | `mode=hashes` 或 `mode=uncommit` 时必填 |
| `filter_expression` | string | — | `mode=filter`：`test.accuracy > 0.8`、`verify.f1_macro >= 0.6`；裸指标名读验证集 |

无法解析的表达式 400，没有模型命中 404。

### 6.9 `infer`

| 参数 | 类型 | 默认 | 说明 |
| --- | --- | --- | --- |
| `input_file` | string | — | **绝对路径**，必须位于本工作区的 `data/` 或 `infer/data/` |
| `table` | string | — | 直接给交接库的一个切分：`train` / `verify` / `test` |
| `model_hashes` | string-list | — | 用哪些模型；缺省 = 本工作区全部已提交模型 |
| `voting_strategy` | string | `single` | `single` / `majority` / `weighted_average` |
| `weights` | json | — | 显式权重：与 `model_hashes` 对齐的数组，或 `{hash: weight}`；每个权重必须是有限非负数 |
| `teacher_forcing` | boolean | true | 窗口模型的历史标签用**真实答案**（true）还是本次预测（false） |
| `retrain_every_days` | integer | 0 | >0 时在打分过程中滚动重训：有日期列时按每 N 个自然日切块，没有日期列时按 test 行顺序每 N 行切块；仅支持带标签的 `table=test` |
| `retrain_include_train` | boolean | true | 每次重训是否纳入训练集历史 |
| `retrain_include_verify` | boolean | true | 每次重训是否纳入验证集历史 |

`input_file` 与 `table` **二选一**，都给或都不给都是 400。

```json
{"command":"infer","args":{"workspace":"demo","table":"test","voting_strategy":"weighted_average",
                           "weights":[2,1]}}
→ {"ok":true,"data":{"result_hash":"9f8e…","input_hash":"5a5a…","input_name":"handoff:test",
                     "row_count":15,"columns":["date","open","close","volume","model_prediction"],
                     "model_hashes":["a1b2…","c3d4…"],"voting_strategy":"weighted_average",
                     "weights":{"a1b2…":2.0,"c3d4…":1.0},"retrain":null,
                     "result_path":"…/infer/result/9f8e….csv"}}
```

**滚动重训**：开启后每个日期块用所选 train/verify 历史加上该块之前的 test 行（必须带真实标签）
重新拟合每个模型，沿用模型文件里的算法与参数，只预测当前块；当前块不参与自己的训练。
没有历史或缺少某个类别的块回退到已提交模型。保存的模型文件不会被改写，各模型的重训预测仍按
`voting_strategy` 合并到同一份结果 CSV。开启时 `data.retrain` 给出
`every_days` / `include_train` / `include_verify` / `date_column` / `blocks`，关闭时为 `null`。
有日期列时必须是 `date`（不区分大小写）或唯一的 `datetime` 列；经过滑动窗口后日期列会变成
`date_0 … date_{n-1}`，此时取最后一个位置（窗口的当前行）；没有日期列时按 test 行顺序每 N 行
一块，`retrain.date_column` 为空字符串。`torch` 模型与 sklearn `previous` 模型不支持这种方式。

### 6.10 `settings`

每个工作区一份 JSON 文档，落在 `meta/settings.json`。服务端**不解释内容**，只负责校验它是
JSON 对象并原样保存；控制台把预处理配方、超参搜索计划与推理默认值放进去。

| 参数 | 类型 | 默认 | 说明 |
| --- | --- | --- | --- |
| `action` | string | `get` | `get` 读取 / `set` 整份替换 |
| `document` | json | — | `action=set` 时必填，必须是一个 JSON 对象 |

`get` 在没有文件时返回 `{"settings":{}, "exists":false, …}`（200，不是 404）；文件存在但不是
合法 JSON 对象时返回 500 `kIoError`。`set` 是**整份替换**而不是合并，空对象也是合法文档。
返回值都带 `path`（绝对路径）与 `text`（人可读摘要）。

控制台把三组内容写进这份文档，服务端不解释它们：

```json
{"version": 1,
 "preprocess": {"source": "prices.csv", "label": "label", "steps": [{"type": "sort"}]},
 "search": {"enabled": true,
            "algorithms": [{"library": "sklearn", "algorithm": "logistic_regression",
                            "space": {"C": {"choices": [0.5, 1]}}, "trials": 8}],
            "strategy": "grid", "trials": 8, "metric": "balanced_accuracy",
            "options": {}, "seed": 7, "device": "cpu", "time_limit_seconds": 0},
 "infer": {"voting_strategy": "majority", "teacher_forcing": false}}
```

`search.enabled` 是**整个工作区**的超参搜索开关，但它只改变客户端的界面：开启后训练页改为
给每个算法填一组搜索空间。服务端本身不读这个开关，`preprocess`、`train`、`hyper-search`
仍然各带各的参数。

---

## 7. 预处理详解

### 7.1 单阶段流程链

`preprocess` 只有一个执行阶段：从上传的数据集重新读取数据，按顺序执行 `steps`，最后一个
**切分流程**输出 train/verify（以及可选的 test），并原子替换 `handoff.sqlite`。旧的
`action=split` / `action=transform` 与 `staged.sqlite` / `split.json` 已移除。

- 流程必须且只能包含一个 `{"type":"split","params":{"split":{...}}}`；
- 滑动窗口流程必须放在切分流程之前；
- 切分流程之后的步骤会分别作用在 train/verify/test 上；
- 用户修改配置后再次 `run` 时，一定从 `data/` 里的原始文件重新开始，不会读取上一次的交接库。

`fit_on` 决定可拟合步骤（标准化、填充、编码、截断）的统计量来自哪里：

- `"train"`（默认）：在训练集上拟合，应用到所有切分 —— 避免验证/测试信息泄漏；
- `"split"`：每个切分各自拟合（严格"数据集内"），推理时用训练集那份状态复现。

### 7.2 内置步骤（`preprocess action=catalog` 给出完整参数表）

| 步骤 | 作用 | 关键参数 |
| --- | --- | --- |
| `select` / `drop` | 保留 / 删除列 | `columns`；`drop.ignore_missing=true` 可跳过不存在的列 |
| `mark_ignored` | 保留列但标记为 `ignored`，不参与模型特征（适合保留 `date` 供滚动重训） | `columns` |
| `rename` | 改名 | `mapping` |
| `cast` | 强制类型 | `mapping`（列 → kind） |
| `sort` | 排序 | `by`、`descending` |
| `merge_aux` | 合并 `data/` 下的第二个 CSV，并在合并前按原生频率生成特征 | `source`、`on`、`how`(left/asof)、`direction`、`fill`(none/ffill)、`shift`、`features`（rolling_z / moving_mean / change / combine）、`columns`、`drop` |
| `filter` | pandas 表达式过滤 | `expression`（如 `close > 0 & volume > 100`） |
| `dedupe` / `dropna` | 去重 / 去空 | `subset`、`keep` / `how` |
| `group` | 每组的首/尾 N 行（少于 N 行的组丢弃） | `by`、`size`、`tail` |
| `fill_missing` | 缺失填充 | `columns`、`method`(mean/median/mode/constant/ffill/bfill/zero)、`value`、按列 `strategies`/`constants` |
| `missing_indicator` | 缺失指示列 | `columns`（默认：所有有缺口的列） |
| `model_impute` | 线性模型填充 | `columns`（默认：所有有缺口的数值列） |
| `clip_outliers` | 截断离群值 | `columns`、`method`(iqr/zscore/quantile/winsorize)、`factor`、`lower`/`upper`、`limits` |
| `scale` | 数值变换 | `columns`、`method`(standard/minmax/robust/log/power/rank_gauss)、`power`、按列 `strategies` |
| `bin_numeric` | 分箱 | `columns`、`method`(quantile/uniform)、`bins` |
| `interaction` | 交互特征 | `columns`、`degree`、`include_squares` |
| `encode` | 类别编码 | `columns`、`method`(onehot/ordinal/target/frequency/hash)、`handle_unknown`、`unknown_value`、`min_frequency`、`max_categories`、`cv_folds`、`smoothing`、`hash_buckets`、`drop_first`；`target` 默认用训练集折外统计（`cv_folds=5`）并可用 `smoothing` 收缩 |
| `text_encode` | 文本特征 | `columns`、`method`(count/tfidf/hash)、`max_features`、`n_features`、`lowercase` |
| `select_variance` / `select_correlation` | 特征过滤 | `columns`、`threshold` |
| `select_model` | 模型选择 | `columns`、`top_k` |
| `balance` | 训练集重采样 | `method`(over/under/smote)、`k_neighbors` |
| `sample_weight` | 样本权重 | `column`、`method`(balanced/inverse)；列角色记为 `ignored`，训练时作为损失权重 |
| `window` | 滑动窗口 | `n`；每 n 行合成一行，非标签列变成 `<name>_i`，标签列保持原名；**必须早于切分** |
| `split` | 切分流程（特殊） | `split`（by=column/random/stratified/time/group）；只含 train/verify 时输出两份，含 test 时输出三份；`test=false` 可显式关闭测试集 |
| `date_calendar` | 日历分解 | `columns`、`parts`（year/quarter/month/week/day/dayofweek/dayofyear/is_weekend/is_month_start/is_month_end/is_quarter_start/is_quarter_end；`weekday` 作为 `dayofweek` 的兼容别名） |
| `date_cyclic` | 周期编码 sin/cos | `columns`、`periods`（`weekday`/`day`/`month`/`year`/`hour` 或秒数） |
| `date_fourier` | Fourier 谐波 | `columns`、`period`（天）、`order` |
| `date_lag` | 滞后特征 | `columns`、`lags` |
| `date_rolling` | 仅用过去行的滚动统计 | `columns`、`windows`、`functions`(mean/std/min/max/sum) |
| `rolling_rank` | 因果滚动百分位排名：当前（或上一）行在尾部窗口内的平均排名，缺失值不参与排名 | `columns`、`window`、`min_periods`（默认 1，不能大于 window）、`include_current`（默认 true；false 时排名上一行）、`suffix`（默认 `_rank<window>`）；**必须早于切分** |
| `date_diff` | 序数、行距、距月末、当月第几周 | `columns` |
| `date_holiday` | 节假日 / 工作日 / 距下个假日 | `columns`、`country`（默认 CN） |
| `finance_clean_prices` | 量价清洗：OHLC 转数值、修正 high/low、删除缺失或非正价格行 | `open`/`high`/`low`/`close`、`repair`、`drop_invalid` |
| `finance_upper_shadow` / `finance_lower_shadow` | 上/下影线比例 | `high`、`open`、`close` / `low`、`open`、`close`、`output` |
| `finance_close_position` / `finance_intraday_return` / `finance_gap` / `finance_range_pct` / `finance_body_ratio` | 收盘区间位置、日内收益、隔夜跳空、振幅比例、实体比例 | 对应的 `high`/`low`/`open`/`close` 与 `output` |
| `finance_return` / `finance_multi_return` | 单周期 / 多周期收益（1/5/20 日等） | `column`、`lag` 或 `lags`、`method`、`prefix`/`output` |
| `finance_ma_ratio` / `finance_bollinger_position` / `finance_macd` / `finance_drawdown` / `finance_range_position` / `finance_streak` | 均线偏离、布林带位置、MACD 柱、20 日回撤、N 日高低区间位置、连续涨跌天数 | `column`、`window`/`fast`/`slow`/`signal`、`output` |
| `finance_volatility` / `finance_atr` / `finance_rsi` / `finance_return_zscore` / `finance_ma_spread` | 波动率、ATR 百分比、RSI、收益 Z 分数、均线价差 | `column` 或 `high`/`low`/`close`，`window`，`fast`/`slow` |
| `finance_volume_ratio` / `finance_turnover_ratio` / `finance_avg_trade_size` / `finance_trade_size_zscore` | 量比、成交额比、平均成交规模、成交规模对数 Z 分数 | `column`、`window` / `turnover`、`volume`、`window`、`log`、`output` |
| `finance_news_score_zscore` / `finance_news_count_log` | 新闻情绪 Z 分数、新闻数量对数 | `column`、`window` / `output` |
| `finance_vwap_ratio` / `finance_volume_zscore` | VWAP 偏离 / 成交量 Z 分数 | `close`/`turnover`/`volume`、`window` / `column`、`window`、`output` |
| `finance_amihud` | Amihud 非流动性 | `column`、`turnover`、`scale`、`output` |

金融步骤统一归入 `finance` 分类，子类别为 `price_action`、`trend`、`volatility`、`volume`、
`sentiment`。滚动统计只使用当前行与之前行；`output` 指定的列已存在时直接报错，不覆盖原列。
`finance_daily` recipe 是完整日线方案：补齐并清洗量价，生成价格行为（含实体比例）、1/5/20 日
收益、5/20 日波动与量比、20 日区间位置、连续涨跌、回撤等跨天特征；用
`log(turnover / volume)` 的 60 日 Z 分数替代随指数水平漂移的原始平均成交规模；删除原始量价与
`split` 列，把 `date` 保留为 `ignored`，按时间切分，并只在训练集上拟合缩尾边界，对 `vwap_ratio`
做 `rank_gauss` 分位映射、对其余特征做鲁棒缩放。滚动窗口只使用当前行及之前行。
`finance_daily_news` 在同一核心链路后追加新闻情绪 Z 分数、新闻数量对数与 1/5 日滞后；它需要
`news_count` 与 `news_score_mean` 列。方案使用内置 CSI300 日线数据的列名
（`volume_source_units`、`turnover_cny`）；其他列名需修改步骤参数。

`merge_aux` 是唯一读取第二个数据文件的步骤：主数据集仍由 `source` 指定，辅助数据集由
`source` 参数指向 `data/` 下的另一个文件（例如 `news.csv`、`macro.csv`）。父进程用与主数据集
相同的 CSV/SQLite 读取器读入辅助表并写入任务目录，worker 只看到任务目录。`features` 在合并
**之前**执行，因此月度宏观的 12 个月 z 分数按 12 个发布观测计算，而不是按日频行计算；
`asof` + `direction=backward` 只取已经发生的发布，`fill=ffill` 把稀疏的月度值带到相邻行，
`shift` 显式声明额外滞后。请求的附加列已存在于主表时直接报错，不覆盖原列。新闻日度表用
`how=left` 精确对齐；宏观发布表用 `how=asof`，并在原始序列上先算 `rolling_z`、`change`
与 `combine`。

**日期特征工程为什么是这几类**：日历分解对树模型最友好；sin/cos 让 12 月 31 日与 1 月 1 日相邻；
Fourier 谐波是让线性/神经网络表达平滑季节形状的标准做法；滞后与滚动只使用过去行，避免泄漏；
节假日表使用成熟的 `holidays` 库（含中国法定节假日与调休）。

### 7.3 pandas 步骤

除了内置步骤，步骤链可以直接调用一组受控的 pandas 操作：

```json
{"type":"pandas","op":"query","params":{"expression":"close > 0 and volume >= 1000"}}
```

`op` 取自 `preprocess action=catalog` 的 `pandas.operations`；每个操作对应一次
DataFrame / Series 调用，`params` 与该操作的参数表一致。`builtin` 非空时表示存在语义
等价的内置步骤（例如 `fillna` 对应 `fill_missing`），内置步骤本身也基于 pandas 实现。
目录的 `categories`、`recipes`、`columns` 分别用于客户端的分类展示、方案模板和列选择器；
`columns` 从当前交接库读取，也就是下一次流程真正会看到的列。

### 7.4 用户 Python 步骤

预处理只有一种脚本语言：Python。`GET /v1/capabilities` 的 `preprocessing` 段给出解释器、
沙箱与限额；`type="lua"` 已退役，提交会返回 400 并提示改用 Python。

两种提交方式，**任选其一**：

```json
{"type":"python","script":"my_step.py","params":{…}}
{"type":"python","source":"def run(ctx, df):\n    …\n    return df","params":{…}}
```

`script` 指向工作区 `meta/scripts/` 下的文件（用
`POST /v1/workspaces/<name>/files?target=meta/scripts&name=my_step.py` 上传）；`source` 直接内联。
`name` 可选，省略时步骤名记为 `inline_<index>`。

脚本契约：

```python
def run(ctx, df):
    close = df['close']
    ctx.state['rows'] = int(len(df))
    ctx.log(f'rows={len(df)}')
    produced = df.copy()
    produced['close_share'] = close / (1.0 + close)
    return produced
```

`df` 是 `pandas.DataFrame`，`pd` 与 `np` 已注入全局；脚本用普通 pandas API 读写即可。
`ctx` 提供：`params` / `state`（在 fit 与 transform 之间、以及写进交接库 `meta` 的字典）/ `split` /
`label` / `seed` / `columns` / `log(message)` / `param(name, default)` / `require(name)` /
`random()` / `hash(text)`。`ctx.split` 在切分前是 `"input"`，切分后是 `"train"` / `"verify"` /
`"test"`（推理重放时是 `"infer"`）。

内置步骤的实现在 `fakedream/preprocess/steps.py`；`preprocess action=catalog` 给出参数表。用户脚本的运行时在 `fakedream/preprocess/pyscript.py`。

**沙箱**：脚本执行前由 `sys.addaudithook` 接管——禁止 `socket` / `subprocess` / `ctypes` /
`multiprocessing` / `shutil` / `pickle` / `shelve` / `sqlite3` 的导入，读写只能落在任务目录与
Python 安装目录内，网络与动态库一律拒绝；脚本里不能写 `import`（`pd`、`np` 已注入）。
默认限额为 60 秒、200000 行、1024 列（以 `GET /v1/capabilities` 为准）：静态检查不通过是
`kScriptRejected`，运行失败或超时是 `kPreprocessFailed`。

### 7.5 滑动窗口流程

切分之前可以放一个内置 `window` 流程：

```json
{"type":"window","params":{"n":3}}
```

- 每 `n` 行合成一行；每个非标签列展开成 `<name>_0 … _name_{n-1}`，下标 0 最早、`n-1` 最接近当前行；
- 流程使用 `preprocess label` 指定的标签列；标签列保持原名（取窗口最后一行的值），供训练和指标使用；
- 行数为 `m − n + 1`；`n` 不能大于数据集行数；
- 该流程必须出现在切分流程之前；放在切分之后会返回 `kInvalidArgument`。

推理时（`infer`）：

- `table=…` 的输入已经是当前预处理方案产出的表，直接打分；模型训练方案不同时 400；
- `input_file` 会先按**该模型自己保存的预处理方案**重放流程链（跳过切分流程，使用训练集状态），
  因此窗口流程会在推理输入上重新展开；输入没有标签列时窗口特征仍然生成，标签列被省略；
- `teacher_forcing` 只影响仍带标签历史特征的旧模型；新窗口流程的模型直接对窗口特征打分。

---

## 8. 训练

### 8.1 库与算法（`train action=catalog` 给出全部参数表）

| 库 | 算法 |
| --- | --- |
| `sklearn` | `logistic_regression`、`lmt`、`lmt_leaf`、`knn`、`decision_tree`、`random_forest`、`extra_trees`、`gradient_boosting`、`naive_bayes`、`mlp`、`svm` |
| `lightgbm` | `gbdt`、`dart` |
| `xgboost` | `gbdt` |
| `torch` | `lstm`、`gru`、`transformer`、`mamba`、`xlstm` |

每个算法的参数都在目录里公开（类型、默认值、上下界），并同时被超参搜索复用。torch 算法额外支持
`epochs` / `batch_size` / `optimizer`(adam/adamw/sgd) / `weight_decay` / `patience` / `grad_clip` /
`dropout` / `device`；`mamba` 暴露 `state_size` / `conv_width` / `expand`，`xlstm` 暴露 `heads` /
`ff_multiplier`，`transformer` 暴露 `nhead` / `ff_multiplier`。

`device` 只对 torch 算法生效：对 sklearn / LightGBM / XGBoost 请求 `cuda` 时，这些算法仍在 CPU
训练，并在响应的 `data.warnings` 中逐条说明。

`lmt` 与 `lmt_leaf` 是两种逻辑模型树（Logistic Model Tree），共享一个 CART 划分，区别在于
逻辑参数的位置：

- `lmt`：把叶子节点的 one-hot 路径指示与原特征拼接，训练**一个全局**逻辑回归；路径信息是
  额外的特征块。
- `lmt_leaf`：CART 只负责路由；**每个叶子单独**训练一个逻辑回归，推理时走到哪个叶子就用
  哪个叶子的参数。只含单一类别的叶子保留带 `leaf_smoothing` 平滑的类别先验。

两者的树参数（`max_depth` / `min_samples_split` / `min_samples_leaf` / `criterion`）与逻辑参数
（`C` / `penalty` / `solver` / `max_iter` / `tol` / `class_weight`）都进入目录与超参搜索；
模型仍以 `payload.kind=sklearn` 的 pickle 信封保存，训练、提交与推理链路不变。

**Mamba 与 xLSTM 为什么自己实现**：官方包依赖 CUDA 工具链与 triton，在只有 CPU 或版本不匹配的机器上
不可用；这里按论文公式用纯 PyTorch 实现（选择性 SSM 与矩阵记忆的指数门控 LSTM），因此 CPU/GPU 都能跑。

### 8.2 模型文件

`fakedream-model/2` JSON 信封：`format` / `library` / `algorithm` / `params` / `columns`（含编码映射）/
`features` / `labels` / `window` / `meta`（`trained_at`、`training_id`、`device`、`channels`、
`layout`、`seed`、`threads`、`label`、编码后的预处理计划）/ `engine`（`name`/`runtime`/`version`）/
`host` / `payload`（`kind`/`encoding`/`sha256`/`bytes`）/ `payload_bytes`（base64）。
`payload.kind` 为 `torch` / `sklearn` / `lgbm_text` / `xgb_json`；只有 `lgbm_text` 与 `xgb_json`
能跨宿主，且要求两端库版本一致。`meta` 中的 `trained_at` 与 `training_id` 参与哈希，因此
"同数据 + 同参数 + 同种子"重新训练会生成新的模型文件而不是覆盖旧文件。

torch 的权重按张量逐个序列化（dtype + shape + 原始字节），避免 zip 的时间戳破坏可复现性；
窗口布局（每个特征列属于第几步、第几个通道）一并存进模型，推理时不需要再问一次。

---

## 9. 超参搜索

### 9.1 搜索空间

由算法的参数表自动推导：数值 → 以**默认值为中心、约一个数量级宽**的区间（再被声明的
`minimum`/`maximum` 夹住，可按 `step` 或 `log` 离散），有 `choices` → 枚举，布尔 → 两值。
声明的上下界往往只是安全上限（`n_neighbors` 到 1000、`epochs` 到 5000），直接整段采样会拟合失败或
跑上几个小时，所以默认区间不会铺满它们。自由字符串（如 `hidden_sizes`）默认不搜索，可用 `space`
显式覆盖：

```json
{"space": {"n_neighbors": {"min": 1, "max": 15, "step": 2},
           "weights": {"choices": ["uniform", "distance"]}}}
```

### 9.2 策略

| 策略 | 机制 |
| --- | --- |
| `random` | 独立均匀采样，最诚实的基线 |
| `grid` | 笛卡尔积（按种子打乱后截断到预算） |
| `bayesian` | **TPE 贝叶斯优化**：按得分把已完成试验分为前 25% 的“好”密度 `l(x)` 与其余“差”密度 `g(x)`，用高斯 KDE 拟合后取 `l(x)/g(x)` 最大的候选点；得分试验不足 4 个时继续均匀采样，无专属选项 |
| `annealing` | 单链模拟退火，单位立方体内高斯邻域 |
| `annealing-multi` | **耦合模拟退火**（CSA）：多条链共享一个由种群能量离散度导出的接受温度，热的链拉出冷的链，无需逐链调温 |
| `perpetual-csa` | CSA + **Perpetual Orbit**：每条链带自己的提议半径，停滞时放大、改进时收缩，半径在区间内循环；接受温度仍来自种群能量离散度。对应论文 *Perpetual Coupled Simulated Annealing for Continuous Optimization*（arXiv:1803.01059），该论文没有可用的成熟库，因此按论文实现 |
| `quantum-annealing` | 量子启发模拟退火（QISA）：逐维以二能级基态占据率 `p = ½(1 − T/√(T²+Γ²))` 在「高斯热扰动」与「关于当前最优点的镜像跳跃」之间坍缩；横向场 `Γ` 按独立 schedule 衰减。**这是经典算法**，不做量子模拟、不承诺量子加速；`Γ=0` 时 `p=0` 且不消耗额外随机数，与 `annealing` 逐 trial 同轨迹 |

`quantum-annealing` 的选项是 `gamma`（初始横向场，默认 0.6）、`gamma_min`（下限，默认 1e-6）与 `tunneling`（每步衰减，默认 0.85）。`gamma=0` 时 `gamma_min` 被强制为 0，这是刻意的：否则第二步起场会被抬离零，破坏与 `annealing` 的等价性。

打分固定使用**验证集**上的 `metric`；每次试验写一行 `search_trial`（参数、得分、耗时、产出模型哈希），
可用 `GET /v1/workspaces/<name>/search` 回放。

---

## 10. 只读视图

### 10.1 工作区文档

`GET /v1/workspaces/<name>` 与 `/context` 是同一份文档：

```json
{"name":"demo","description":"first run","path":"D:/…/workspaces/demo",
 "created_at":"2026-10-20T10:15:00+08:00","updated_at":"2026-10-20T10:16:00+08:00",
 "has_metadata":true,"is_default":false,
 "stage":{"name":"trained","summary":"2 trained model(s): commit the ones to keep"},
 "counts":{"log":3,"meta":2,"meta/scripts":0,"data":1,"preprocessed":3,"models":2,"evaluations":2,
           "infer/data":0,"infer/result":0},
 "directories":[{"key":"data","path":"…","purpose":"…","exists":true,"file_count":1,"bytes":254,"created_up_front":true}, …],
 "operations":[{"command":"train","operation":"train","action":"","summary":"…","available":true}, …],
 "has_handoff":true,"has_database":true}
```

阶段阶梯（由已存在的最靠后的产物决定）：`scored` → `committed` → `trained` → `preprocessed` →
`has-data` → `empty`。

### 10.2 其它读取端点

| 端点 | 内容 |
| --- | --- |
| `GET /v1/workspaces` | 工作区列表（阶段、计数、目录计数） |
| `GET /v1/workspaces/:name/inventory` | 文件清单：每个目录的 `file_count` / `files[]` / `hidden_files`，以及 `blocking_files`（不带 force 就删不掉的文件数） |
| `GET /v1/workspaces/:name/files?target=data` | 单个固定目录的文件列表（`file_count` / `bytes` / `files[]`）；数据页只读 `data`，不再扫描模型与结果目录 |
| `GET /v1/workspaces/:name/models` | 模型行 + 计数；过滤器 `committed` / `algorithm` / `is_best`；`file.exists` 说明模型文件还在不在 |
| `GET /v1/workspaces/:name/models/:hash/evaluation` | 某个模型在某个切分上的逐行预测（`split` 默认 `test`） |
| `GET /v1/workspaces/:name/jobs` | 任务行 + 四态计数；`status` 在最近同页窗口内过滤 |
| `GET /v1/workspaces/:name/inferences` | 推理记录分页（每行带结果/输入文件是否还在） |
| `GET /v1/workspaces/:name/inferences/:hash` | 结果文件本身的一页：`columns`、`rows`（文本，不做类型转换）与整份文件的 `summary`（预测分布、特征列数、类别数；输入含真实标签时还有正确率、平衡正确率、宏精确率/召回率/F1、MCC、Kappa 和混淆矩阵） |
| `GET /v1/workspaces/:name/handoff` | 交接库里某个切分的原始行；没有交接库时 `has_handoff:false` 而不是 404 |
| `GET /v1/workspaces/:name/dataset` | 一份数据集的探针：列、类型、前 50 个取值、null 数、`rows_sampled` |
| `GET /v1/workspaces/:name/scripts` | 已保存的用户脚本（名字、字节、`sha256`） |
| `GET /v1/workspaces/:name/search` | 最近一次（或 `job_id` 指定的）搜索的试验轨迹 |
| `GET /v1/history` | 交接库的合并分页，可带 `start_date` / `end_date`；只写日期的 `end_date` 含当天整天（带时分秒则按给定时刻闭区间），无法解析的日期返回 400；`date_field` / `label_field` 由列映射推导 |

分页：`offset/limit` 或 `page/page_size`，两种写法不能混用；各端点的 `limit` 上限不同
（默认 100，`handoff` 200/5000，`dataset` 2000，`inferences/:hash` 5000）。

### 10.3 上传

`POST /v1/workspaces/<name>/files?target=data|infer/data|meta/scripts&name=…&overwrite=1`

请求体是**文件内容本身**（不是 multipart）：

```bash
curl -X POST "$BASE/v1/workspaces/demo/files?target=data&name=prices.csv" \
     -H 'Content-Type: application/octet-stream' --data-binary @prices.csv
```

```json
{"workspace":"demo","target":"data","name":"prices.csv","bytes":254,"sha256":"b8b1…",
 "path":"D:/…/workspaces/demo/data/prices.csv","created":true,"replaced":false}
```

- `data/` 同名文件已存在且没带 `overwrite=1` → **409**；
- `infer/data/` 按内容哈希命名，同一份字节上传两次是一个文件（`created:false`），原始文件名记在
  `meta/uploads.json` 里用于展示；
- 整个请求体有 **64 MiB** 上限，超出回 **429**（`kResourceLimitExceeded`）；更大的文件请直接拷贝
  到 `data/`，再重读库存；
- 文件名只取 basename，`..`/路径分隔符/保留设备名都被拒绝。

### 10.3.1 删除一个数据集

`DELETE /v1/workspaces/<name>/files?target=data&name=prices.csv`

只删除 `data/` 里的单个文件，其它目录（`infer/data`、`meta/scripts`）不属于这个端点——它们要么按内容
哈希命名，要么随工作区一起删除。

```json
{"workspace":"demo","target":"data","name":"prices.csv","bytes":254,
 "path":"D:/…/workspaces/demo/data/prices.csv","removed":true}
```

- `target` 只接受 `data`，其它取值回 **400**（`kInvalidArgument`）；
- 文件不存在回 **404**（`kNotFound`）；
- 文件名规则与上传一致：只取 basename，`..`、路径分隔符与保留设备名都被拒绝；
- 已训练模型、切分与推理记录不引用原始文件，删除后它们仍然可用。

### 10.4 删除工作区

`DELETE /v1/workspaces/<name>[?force=1]`：内容非空时 **409**，`force=1` 才连内容一起删；
默认工作区同样需要 `force=1`。

---

## 11. 事件流

`GET /v1/events` 返回 **NDJSON**（不是 SSE）：一行一个 JSON，无握手、无帧头。

| `event` | 字段 | 何时发 |
| --- | --- | --- |
| `ready` | `protocol:"ndjson/1"` | 订阅建立后的第一行 |
| `progress` | `stage`、`current`、`total`、`message?` | 长任务上报进度 |
| `log` | `level`、`message`、`fields?` | 任务日志（用户脚本的 `ctx.log` 也走这里） |
| `heartbeat` | — | 空闲超过 `server.heartbeat_seconds` |
| `result` | `command`、`ok`、`exit_code`、`data`/`error` | 命令结束 |

- 新订阅者先收到 `ready`，随后**重放**最近 `tool.log_ring_size` 行，再接收实时帧（先入队再注册，
  历史不会与实时交错）。
- 订阅上限是 `server.worker_threads − 1`，再多回 **429**；每个订阅者一个 1 MiB 有界队列，
  不读的客户端会被回收，服务端内存不会无界增长。
- `HEAD /v1/events` 只回响应头；`server.events_enabled=false` 时回 **501**（`kNotImplemented`）。
- 浏览器端要用 `fetch` + `ReadableStream` 按行读（`EventSource` 不适用）。

---

## 12. 隔离与安全

- 所有客户端可影响的路径都经过 `Layout`：拒绝 `..`、绝对路径逃逸、符号链接与保留设备名；
  落点永远在 `fd_data/workspaces/<name>/` 之内。
- `infer --input_file` 只接受位于本工作区 `data/` 或 `infer/data/` 内的绝对路径。
- 工作区之间不共享数据集、数据库、日志或模型；推理只使用本工作区已提交的模型。
- 用户脚本在独立子进程里运行（§7.4）：审计钩子禁止文件、网络与子进程
  访问，父进程按墙钟预算终止 worker。
- 只监听回环地址；同一数据根只允许一个进程写入。

---

## 13. 一次完整会话（curl）

```bash
python -m fakedream --port 8899 --data-root ./fd_data --no-log-file &
BASE=http://127.0.0.1:8899

curl -s $BASE/v1/health
curl -s $BASE/v1/commands | head -c 400

curl -s -X POST $BASE/v1/workspaces -H 'Content-Type: application/json' \
     -d '{"name":"demo","description":"first run"}'

curl -s -X POST "$BASE/v1/workspaces/demo/files?target=data&name=customers.csv" \
     -H 'Content-Type: application/octet-stream' --data-binary @customers.csv

curl -s -X POST $BASE/v1/command -H 'Content-Type: application/json' -d '{
  "command":"preprocess",
  "args":{"workspace":"demo","source":"customers.csv","label":"label","ids":["id"],
          "split":{"by":"column","column":"part","assign":{"a":"train","b":"verify","c":"test"}},
          "steps":[{"type":"scale","params":{"columns":["amount"]}}]}}'

curl -s -X POST $BASE/v1/command -H 'Content-Type: application/json' -d '{
  "command":"train",
  "args":{"workspace":"demo","library":"sklearn","algorithm":"logistic_regression"}}'

curl -s -X POST $BASE/v1/command -H 'Content-Type: application/json' -d '{
  "command":"commit","args":{"workspace":"demo","mode":"filter",
                             "filter_expression":"test.accuracy >= 0.6"}}'

curl -s -X POST $BASE/v1/command -H 'Content-Type: application/json' -d '{
  "command":"infer","args":{"workspace":"demo","table":"test","voting_strategy":"majority"}}'

curl -N $BASE/v1/events     # 另开一个终端看进度
curl -s -X DELETE "$BASE/v1/workspaces/demo?force=1"
```

---

## 14. 前端接入要点

- **CORS**：所有响应回显 `Origin`，允许 `GET/POST/DELETE/OPTIONS`，预检直接 204；
  本地另一个端口的页面可以直接调用。
- **错误处理**：只看 `ok` 与 `error.code`；`number` 稳定，可用于映射文案。
- **进度**：长任务期间订阅 `/v1/events`；命令本身是同步返回的，事件流只用于展示。
- **分页**：列表一律 `offset/limit`（或 `page/page_size`），响应里带 `total` / `matched` / `count`，
  三者语义不同：`count` 是整表、`matched` 是过滤后、`total` 是当前结果集。
- **谨慎相信缓存**：模型、结果、输入都按内容哈希命名，可以直接做长缓存；工作区文档与库存每次现算。

---

## 15. 维护约定

- **改命令或参数**：只改 `fakedream/commands/handlers.py` 里的 `CommandSpec`，
  `GET /v1/commands` 与 `GET /v1/help` 自动跟着变；然后同步本文件。
- **改步骤**：改 `fakedream/preprocess/steps.py`（内置）或 `pyscript.py`（用户脚本运行时），
  `fakedream/preprocess/builtin.py` 只声明参数元数据；目录端点会自动反映新的参数表。
- **改表 / 文件命名 / 哈希**：改 `fakedream/db.py` 的 schema 与 `fakedream/layout.py` 的目录表。
- **测试是契约**：`tests/` 是这些形状的可执行规范，接口一变它们会先红；
  `pytest --cov=fakedream` 的行覆盖率门槛是 100%。
