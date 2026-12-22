# FakePurity

FakePurity 是一个**只保留 Python 宿主的单机机器学习工作台**：导入 CSV、用内置流程或 Python
脚本做预处理、训练与超参搜索、提交模型、批量推理，全部在本机完成，经回环 HTTP API 对外提供服务。

仓库提供三套前端界面，共享同一个宿主与契约：

- `simple-web/`：React 18 + antd 5 的薄控制台，只通过 `fakedream-sdk` 访问宿主（关键字 `dev`）；
- `static/`：来自 V2 的静态工作台，保留原视觉、9 步流程与 3D 动画，经浏览器侧兼容层接入（关键字 `rel`）；
- `docs/`：Astro Starlight 文档站（关键字 `doc`）。

```text
   simple-web/（React 控制台）        static/（V2 静态工作台）
              │                                │ fd-api.js 兼容层
          sdk/ fakedream-sdk                   │
              └───────────────┬────────────────┘
                              │ HTTP 127.0.0.1
                              ▼
   python/  fakedream 宿主：预处理 → 训练 → 超参搜索 → 提交 → 推理
                              │
   contract/  命令、错误码、能力、模型信封、脚本契约与夹具

   docs/      独立的 Astro Starlight 文档站（npm 项目）
```

> **命名**：仓库目录叫 `FakePurity`，Python 包、npm 包与 HTTP 契约仍沿用 `fakedream`
> 前缀（`fakedream`、`fakedream-sdk`、`fakedream-model/2`）。改名会波及导入路径与
> 契约标识，不在本仓库的改动范围内。

## 1. 仓库结构

| 路径 | 内容 | 语言 | 文档 |
|---|---|---|---|
| `python/` | `fakedream` 宿主：预处理、训练、超参搜索、提交、推理，经 HTTP 暴露 | Python 3.11+ | [README](python/README.md) · [API](python/api.md) |
| `sdk/` | `fakedream-sdk`：唯一客户端入口，类型化的资源与命令通道 | TypeScript | [README](sdk/README.md) |
| `simple-web/` | React 18 + antd 的薄控制台，仅通过 SDK 访问宿主 | TypeScript / React | [README](simple-web/README.md) |
| `static/` | V2 静态工作台：beginner / advanced / guide / showcase / showcase-3d / start-ui | HTML / CSS / JS | [STATIC-UI.md](STATIC-UI.md) |
| `contract/` | 宿主与客户端唯一共享的协议：命令、错误码、能力、模型信封、FD-Tab 与夹具 | JSON / Python | [commands.json](contract/commands.json) |
| `docs/` | 文档站（Astro Starlight），本身是一个 npm 项目 | Markdown / MDX | [README](docs/README.md) |
| `scripts/` | 仓库级质量门禁与离线调参脚本 | Python | 本文件 §5 |
| `third_party/` | 占位目录，当前不随仓库分发第三方二进制 | — | [README](third_party/README.md) |

引擎只有一份：`python/`。没有 C++ 后端、没有 WebAssembly 宿主、没有第二套训练实现，
因此不存在"两端行为对齐"的问题——`contract/` 是规格，`python/` 是实现，测试负责比对两者。
仓库根目录的 `launch.py` 是三套前端的统一入口；`launch_static.py` 与 `run_static.ps1`
是只启动静态工作台的旧入口。

## 2. 安装与运行

### 2.1 Python 宿主

```bash
python -m venv .venv
.venv/Scripts/pip install -r python/requirements.txt      # Windows
.venv/bin/pip install -r python/requirements.txt          # Linux / macOS
```

只启动宿主（例如自己跑控制台或直接调 API）：

```bash
cd python && python -m fakedream --port 8899
```

### 2.2 Node 依赖（首次）

```bash
cd sdk && npm ci && npm run build        # simple-web 以 file: 依赖引用它
cd simple-web && npm ci
cd docs && npm ci
```

### 2.3 统一启动入口

```bash
python launch.py              # 默认 dev
python launch.py dev          # simple-web 控制台
python launch.py rel          # static 静态工作台
python launch.py doc          # docs 文档站
```

| 关键字 | 前端 | 启动的进程 | 默认地址 | 前置依赖 |
|---|---|---|---|---|
| `dev` | `simple-web/` | Python 宿主 + Vite dev server | `http://127.0.0.1:5173/?backend=http://127.0.0.1:8899` | 宿主依赖、`sdk` 构建、`simple-web` 依赖 |
| `rel` | `static/` | Python 宿主（`--static-root static`） | `http://127.0.0.1:8899/` | 仅宿主依赖 |
| `doc` | `docs/` | Astro dev server（不启动宿主） | `http://127.0.0.1:4321/` | Node、`docs` 依赖 |

`launch.py` 会等待宿主 `/v1/health` 或前端服务就绪后再打开浏览器；已在监听且识别为本项目的
进程会被复用，Ctrl+C 只停止本脚本启动的进程。`--backend-port`、`--web-port`、`--data-root`、
`--python`、`--timeout`、`--no-browser` 的说明见 `python launch.py --help`；与所选前端无关的
选项会被明确拒绝（例如 `doc --backend-port`、`rel --web-port`）。

控制台没有连接页，地址经 `?backend=` 传入并记在 `localStorage`，打开即进入工作区的第一项
（`数据`），详见 [simple-web/README](simple-web/README.md#连接)。旧的 `python launch_static.py`
（或 `run_static.ps1`）仍可单独启动静态工作台，等价于 `rel`。

手动启动前端：

```bash
cd simple-web && npm run dev             # http://127.0.0.1:5173
cd docs && npm run dev                   # http://127.0.0.1:4321
```

### 2.4 依赖策略

| 类别 | 唯一来源 | 说明 |
|---|---|---|
| Python | 仓库根 `.venv` | 全仓唯一的虚拟环境；`python/requirements.txt` 是唯一清单 |
| LightGBM / XGBoost | `python/requirements.txt` | 固定 `4.7.0` / `3.4.1`：模型载荷文本与夹具按这两个版本录制 |
| 文本情绪分析 | `python/requirements.txt` | `vaderSentiment`，供用户 Python 预处理脚本做新闻情绪打分 |
| Node | 各包的 `package-lock.json` | `sdk/`、`simple-web/`、`docs/` 各自独立 |

## 3. 主要能力

### 预处理

- **65 个内置流程、10 个内置配方**：覆盖清洗、数值变换、类别编码、时间序列、缺失值、特征选择、
  样本平衡、日期特征、金融特征与外部数据合并；每个流程都有类型化参数，控制台按目录动态渲染。
- **`merge_aux`**：读取同一工作区 `data/` 下的第二个 CSV，支持 `left` 精确合并与 `asof` 时间对齐、
  前向填充、行移位与列选择；`features` 在合并前按辅助表的原生频率计算 `rolling_z`、`moving_mean`、
  `change`、`combine`，避免把月度宏观值按日频重复统计。
- **`rolling_rank`**：因果滚动百分位排名，支持 `include_current` 与 `min_periods`，必须早于切分。
- **金融特征**：`finance` 分类含 `price_action`、`trend`、`volatility`、`volume`、`sentiment`
  五个子类，包含 `finance_body_ratio`、`finance_trade_size_zscore` 等步骤；`finance_daily` 与
  `finance_daily_news` 是完整的日线配方。
- **防泄漏**：每个流程链恰好一个 `split`；切分前的可拟合流程只从训练行学习状态，切分后的缩尾、
  `scale`（含 `rank_gauss` 分位映射）只使用训练集统计，推理时按保存的状态重放。
- **用户 Python 脚本**：在受限子进程中运行，与内置流程共用同一套流程链、`split` 与重放机制。

### 训练、搜索与推理

- **21 种算法**：
  - `sklearn`：`logistic_regression`、`lmt`、`lmt_leaf`、`knn`、`decision_tree`、`random_forest`、
    `extra_trees`、`gradient_boosting`、`naive_bayes`、`mlp`、`svm`、`constant`、`previous`；
  - `lightgbm`：`gbdt`、`dart`；
  - `xgboost`：`gbdt`；
  - `torch`：`lstm`、`gru`、`transformer`、`mamba`、`xlstm`。
- **逻辑模型树**：`sklearn/lmt` 把叶子 one-hot 路径拼进一个全局逻辑回归；`sklearn/lmt_leaf`
  让 CART 只负责路由、每个叶子单独训练逻辑回归，单类别叶子使用带 `leaf_smoothing` 平滑的类别先验。
- **超参搜索**：7 种策略（`random`、`grid`、`bayesian`、`annealing`、`annealing-multi`、
  `perpetual-csa`、`quantum-annealing`）；10 个常规指标加 6 个 `target_weighted_*` 指标，后者通过
  `target_weighting` 在 train/verify 特征上估计验证集权重，不读取 test。
- **推理与评估**：多模型加权投票、逐模型权重、test 推理与按日历天分块的滚动重训（每块只用该块
  之前的历史，模型文件不被改写）；评估页按训练时间倒序展示，支持提交/撤回模型与结果明细。
- **解释**：控制台在浏览器内配置 LLM，项目摘要与数据块引用一起渲染。

### 工作区与性能

- 工作区上下文、列表与阶段使用 `os.scandir` 的目录计数；数据页通过
  `GET /v1/workspaces/:name/files?target=data` 只读取 `data/`，不再为展示数据集扫描模型、评估与
  推理目录。
- 符号链接、Windows junction 与非普通文件不计入统计，也不会被复制或删除；不可读目录按跳过处理。
- 文件清单接口仍保留给需要完整目录视图的调用方。

### 近期更新

- 新功能：`rolling_rank`、`merge_aux`、`finance_body_ratio`、`finance_trade_size_zscore`、
  `scale method=rank_gauss`、`finance_daily_news` 配方、`sklearn/lmt` 与 `sklearn/lmt_leaf`、
  `target_weighted_*` 指标与 `target_weighting`。
- 性能：工作区导航与目录统计大幅加速（大工作区进入与列表从秒级降到毫秒级）。
- 修复：`rank_gauss` 重复值与无穷值、切分前拟合流程的泄漏、历史日期边界的 NaT/时区处理、
  超大整数/NaN/Infinity 参数、深层 JSON 请求、重复表头、非排序日期的节假日距离、推理输入
  非有限值等；完整列表见 [CHANGELOG.md](CHANGELOG.md)。

## 4. 客户端与契约

- `simple-web/` 只 import `fakedream-sdk`，不直接 `fetch`，因此请求形状只有 SDK 一处描述。
- `sdk/` 提供类型化的资源与命令通道（工作区、文件、模型、任务、事件等），`workspaces.files()`
  对应新的单目录文件清单接口。
- `contract/tests/test_conformance.py` 会启动真实宿主、把 `contract/fixtures/` 里的每个请求
  重放过一遍；`test_contract.py` 把 `errors.json` 与 `ErrorCode` 枚举逐项对齐。改单边而不改
  另一边，会红的是测试，不是线上行为。

## 5. 质量门禁

每个包保留自己的门禁；根脚本只聚合，不降低任何阈值。

| 包 | 门禁 | 强制内容 |
|---|---|---|
| `python/` | `scripts/run_coverage.py --jobs 8` | 行覆盖率 100%（`fail_under = 100`） |
| `python/` | `scripts/check_test_ratio.py` | 测试/生产代码行数比棘轮 |
| `sdk/` | `npm run verify` | typecheck、语句/行/函数 100%、2.0x 比率、构建 |
| `contract/` | `pytest contract/tests --cov=contract/tools --cov-fail-under=100` | schema、夹具、工具包与实时一致性 |
| 仓库 | `scripts/test_quality.py --enforce` | 有效行数、每例断言数、重复用例、8-gram 克隆 |
| 仓库 | `scripts/hygiene.py` | 忽略规则双向校验、工作树干净、体积上限 |
| 仓库 | `scripts/privacy_scan.py` | 不出现本机绝对路径与联系方式 |

```bash
# Python host
cd python && ../.venv/Scripts/python.exe scripts/run_coverage.py --jobs 8
cd python && ../.venv/Scripts/python.exe scripts/check_test_ratio.py

# TypeScript clients
cd sdk        && npm run verify
cd simple-web && npm run typecheck && npm run build

# Contract
python -m pytest contract/tests -q --cov=contract/tools --cov-branch --cov-fail-under=100

# Repository gates
python scripts/test_quality.py --enforce --ignore-ratio
python scripts/hygiene.py
python scripts/privacy_scan.py
```

协作约束见 [AGENTS.md](AGENTS.md)。

## 6. 仓库卫生

`.gitignore` 覆盖测试与覆盖率产物（`.runtime/`、`python/tests/.runtime/`、`.coverage*`、
`.coverage-shards/`、`.e2e-data/`、`.pytest_cache/`）、虚拟环境与依赖缓存（`.venv/`、
`node_modules/`）、构建产物（`dist/`、`build/`、`.astro/`）、宿主数据（`fd_data/`）、
本地研究产物（`reports/`、`external_data/`、`.screenshots/`）与本地规划笔记
（`/SYNC.md`、`/spec.md`、`/tasks.md`）；`.gitattributes` 固定换行符为 LF。提交前双向校验：

```bash
git ls-files -ci --exclude-standard    # 必须为空：没有"已被跟踪却又被忽略"的文件
git status --short                     # 只应出现有意的改动
```

## 7. 与上游 FakeDream 的差异

本仓库由 `twilight/FakeDreamV2` 派生，并移除了其中的 Web（浏览器）训练与推理支持：

- 删除 `browser/`（wasm + TF.js + WebGPU 宿主）与 `simple-web` 中的 Worker 入口；
- 删除 `backend/`（C++ HTTP 引擎，同时是 wasm 内核）与 `libs/mamba`、`libs/xlstm`；
- 删除根 CMake 构建、Emscripten 预设与 `third_party/dependencies.json`；
- SDK 去掉 `host` 分叉与 `WorkerTransport`，只保留 HTTP；
- 契约去掉 `gpu-limits.json`、`weight-map.json` 与 `fdw`/`tfjs` 载荷类型；
- 文档站删除 C++ 后端、C++ 库与迁移报告，保留 Python、SDK、控制台；
- 另保留 V2 静态工作台 `static/`，通过 `launch.py rel` 或 `launch_static.py` 接入。

## 8. 许可

各包保留自己的许可证：Python 与 SDK 见 `python/pyproject.toml` / `sdk/package.json`。
