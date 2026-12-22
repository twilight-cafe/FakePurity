# FakeDream

一个跑在本机回环地址上的机器学习工作台：**预处理 → 训练 → 超参搜索 → 提交 → 推理**，
所有能力都通过 HTTP 暴露，数据放在项目下的 `fd_data/`，不同工作区彼此隔离。

- 服务：Python 3.11+，只监听 `127.0.0.1` / `::1` / `localhost`，单机单租户，无登录。
- 客户端：任意 HTTP 客户端；前端可以在本地另一个端口，CORS 已经放通。
- 训练后端：scikit-learn、LightGBM、XGBoost、PyTorch（CPU / CUDA 都支持，可切换）。
- 接口规范：[api.md](api.md)。接口自省：`GET /v1/commands`、`GET /v1/help`。

---

## 1. 安装

本包是 [FakePurity](../README.md) 的一部分，安装在 `python/` 目录下；
整个仓库共用**仓库根目录**的一个虚拟环境（不要在这里再建一个）：

```bash
cd <仓库根>/                       # 即包含 README.md 的那一层
python -m venv .venv

# Windows
.venv\Scripts\python.exe -m pip install -r python/requirements.txt
# Linux / macOS
./.venv/bin/python -m pip install -r python/requirements.txt
```

下文所有 `python` 命令都在 `python/` 目录下执行，即 `cd python && ../.venv/Scripts/python.exe …`
（Linux / macOS 为 `../.venv/bin/python`）。

PyTorch：`requirements.txt` 里的 `torch` 来自 PyPI（Windows 上默认就是带 CUDA 的构建，可用
`--index-url https://download.pytorch.org/whl/cpu` 换成纯 CPU 版）。服务按 `device` 参数选择设备：
`auto` 优先 CUDA，没有 GPU 时自动回落 CPU；显式 `cuda` 在没有可用设备时返回 `kAlgorithmUnavailable`。

## 2. 运行

```bash
python -m fakedream --port 8899 --data-root ./fd_data
# 或： python -m fakedream --port 0 --print     # 只看生效配置
```

启动横幅是一行 JSON（脚本可据此取端口）：

```json
{"event":"ready","host":"127.0.0.1","port":8899,"data_root":"…/fd_data","pid":1234,"version":"1.0.0"}
```

数据根默认是项目下的 `fd_data/`，不存在时自动创建；同一数据根同时只允许一个进程（`fakedream.lock`）。
完整开关见 [api.md §2](api.md)。

### Linux 说明

代码不依赖 Windows：路径用 `pathlib`，进程锁用 `fcntl.flock`（Windows 用 `msvcrt`），
脚本沙箱用 `sys.executable`，没有 shell 调用。在 Linux 上按上面的命令即可运行。
本机若无法使用 WSL，Linux 侧未做实机验证；可移植性由平台分支的单元测试与不依赖平台 API 的实现保证。

## 3. 五分钟上手

```bash
# 1. 建工作区并上传数据
curl -s -X POST localhost:8899/v1/workspaces -H 'Content-Type: application/json' \
     -d '{"name":"demo"}'
curl -s -X POST "localhost:8899/v1/workspaces/demo/files?target=data&name=prices.csv" \
     -H 'Content-Type: application/octet-stream' --data-binary @prices.csv

# 2. 预处理：排序 → 3 行滑窗 → 按 part 列切分（一次运行完成）
curl -s -X POST localhost:8899/v1/command -H 'Content-Type: application/json' -d '{
  "command":"preprocess",
  "args":{"workspace":"demo","source":"prices.csv","label":"next_day_up","ids":["symbol"],
          "steps":[{"type":"sort","params":{"by":["date","symbol"]}},
                   {"type":"date_cyclic","params":{"periods":["weekday","month"]}},
                   {"type":"window","params":{"n":3}},
                   {"type":"split","params":{"split":{"by":"column","column":"part",
                     "assign":{"train":"train","verify":"verify","test":"test"}}}}]}}'

# 3. 训练两个模型
curl -s -X POST localhost:8899/v1/command -H 'Content-Type: application/json' -d '{
  "command":"train",
  "args":{"workspace":"demo","algorithms":[
     {"library":"sklearn","algorithm":"logistic_regression"},
     {"library":"lightgbm","algorithm":"gbdt","params":{"n_estimators":200}}]}}'

# 4. 超参搜索（耦合模拟退火）
curl -s -X POST localhost:8899/v1/command -H 'Content-Type: application/json' -d '{
  "command":"hyper-search",
  "args":{"workspace":"demo","library":"torch","algorithm":"lstm","strategy":"perpetual-csa",
          "trials":12,"space":{"hidden_size":{"min":8,"max":64,"step":8}}}}'

# 5. 提交并推理
curl -s -X POST localhost:8899/v1/command -H 'Content-Type: application/json' -d '{
  "command":"commit","args":{"workspace":"demo","mode":"filter",
                             "filter_expression":"test.accuracy >= 0.6"}}'
curl -s -X POST localhost:8899/v1/command -H 'Content-Type: application/json' -d '{
  "command":"infer","args":{"workspace":"demo","table":"test","voting_strategy":"majority"}}'
```

结果文件在 `fd_data/workspaces/demo/infer/result/<hash>.csv`：输入的全部列 + 末尾一列
`model_prediction`，可以逐行对照。

## 4. 目录结构

```
fakedream/
  cli.py            启动参数、配置分层、进程锁、横幅
  config.py         SETTINGS 表：类型、边界、来源
  errors.py         错误码（number 与 exit_code 是契约）
  events.py         NDJSON 事件中心（环形重放 + 有界队列）
  core.py           工作区服务、阶段阶梯、任务生命周期、启动恢复
  layout.py         唯一的路径安全边界
  db.py             SQLite 簿记库
  data/             读取/类型推断、切分、列映射、滑窗
  preprocess/       分类流程目录、内置步骤、日期特征、Python 沙箱、单阶段流程链
  train/            算法目录、适配器、指标、模型信封、torch 模型
  search/           搜索空间与七种策略（随机/网格/贝叶斯 TPE/退火/CSA/Perpetual CSA/量子启发 SA）
  infer/            输入解析、窗口重放、投票、结果写出
  http/             路由、服务器、只读视图
sandbox_runner.py   1.x 遗留模块；用户脚本走 Python 沙箱，不再调用
fd_utils.py         1.x 遗留模块；用户脚本直接使用 pandas，不再调用
tests/e2e/          端到端用例（真实 HTTP）
tests/unit/         逐模块单元测试
doc/                Astro Starlight 文档站（独立 npm 项目）
```

## 5. 设计要点

**单阶段流程链。** 一次 `preprocess` 从原始文件开始，按顺序执行内置流程、pandas 操作或用户 Python
脚本，最后由唯一的 `split` 流程输出 train/verify（可选 test）并原子替换交接库。旧的
`action=split` / `action=transform` 与 `staged.sqlite` 已移除；重新运行不会复用旧结果。

**防泄漏的默认。** 标准化、填充、编码、截断默认在**训练集**上拟合再应用到其余切分（`fit_on="train"`），
需要严格"数据集内"处理时改成 `fit_on="split"`。

**滑窗。** 内置 `window` 流程只接受 `n`，使用 `preprocess label` 指定的标签列；每 n 行合成一行：非标签列变成
`<name>_0 … <name>_{n-1}`，标签列保持原名。它必须放在切分之前；推理时 `input_file` 会重放
记录下来的流程链（跳过切分），因此上传的新数据和训练时的处理完全一致。

**可复现的产物。** 推理输入与推理结果按内容哈希命名，同样的输入重跑一次是空操作。模型文件按
信封内容的 SHA-256 命名，信封的 `meta` 记录微秒级 `trained_at` 与唯一 `training_id` 并参与哈希，
所以同样的数据 + 参数 + 种子重新训练会得到新的模型，旧模型不会被覆盖。

**隔离。** 客户端能影响的所有路径都经过 `Layout`（拒绝 `..`、绝对路径逃逸、符号链接、设备名）；
跨工作区只有一条通道 —— 预处理热身时借入另一个工作区的**模型**。

**用户脚本的沙箱。** 子进程 + 最小环境 + 审计钩子：越界读写、网络、子进程、动态库加载全部拒绝，
超时被杀；任何违规都变成 `kPreprocessFailed` 并带原始信息。

**Perpetual CSA。** 论文（arXiv:1803.01059）没有可用的成熟库，这里按论文实现：多条链共享由种群能量
离散度导出的接受温度（耦合），每条链的提议半径按"停滞放大、改进收缩"的轨道循环（Perpetual Orbit），
因此不需要人工调温。

## 6. 测试

```bash
# 全部测试 + 100% 行覆盖率门槛
python -m pytest tests --cov=fakedream --cov-report=term-missing

# 只跑端到端（真实 HTTP 服务）
python -m pytest tests/e2e
```

- `tests/e2e/`：互不重复的端到端用例，既覆盖每条命令的主路径，也覆盖这些边角：
  单阶段流程链与可选 test、从原始文件重新运行并覆盖旧结果、窗口必须早于切分、分号 TSV 与
  `null_token`、SQLite 多表选择、列角色（id / ignored）、分组与滑窗、序数与目标编码、
  训练集拟合 vs `fit_on="split"`、带参数与状态的用户脚本及其失败诊断、工作区隔离、参数越界、
  搜索可复现与网格预算、`commit best`、权重映射与额外列、结果分页复用、静态控制台、事件重放、
  重启后的任务恢复与配置持久化。
- `tests/unit/`：按模块补齐分支，含错误路径、类型强制、SQLite 往返、模型信封、torch 结构、HTTP 写入路径。
- 覆盖率门槛写在 `pyproject.toml`（`fail_under = 100`），只豁免进程入口 `fakedream/__main__.py` 与
  POSIX 平台分支（`# pragma: no cover`）。

## 7. 文档站

`doc/` 是用 [Astro Starlight](https://starlight.astro.build/) 构建的文档站，内容与 `api.md` / 本文件
对齐，带侧边栏、全文搜索、暗色模式与移动端布局。

```bash
cd doc
npm install
npm run dev       # 本地预览 http://localhost:4321
npm run build     # 静态产物在 doc/dist
npm run preview   # 预览构建产物
```

文档页在 `doc/src/content/docs/`（Markdown / MDX），导航在 `doc/astro.config.mjs`。
部署到子路径（例如 `/doc`）时，打开配置里的 `base: '/doc'` 再构建即可。

## 8. 常见问题

**Q：端口被占用？** `--port 0` 让系统分配，实际端口在启动横幅里。

**Q：训练报 "the input is missing feature columns"？** 上传的推理文件缺少训练时的特征列，
错误信息会列出缺哪几列；窗口模型还需要 `window` 长度的历史。

**Q：为什么 `commit` 之后 `models` 里还有未提交的模型？** 未提交的模型不会参与默认推理，
但仍保留在列表里供挑选；`?committed=1` 只看已提交的。

**Q：GPU 没被用上？** 检查 `torch.cuda.is_available()`；torch 算法传 `device:"cuda"`，
或把 `train.device` 设为 `cuda`。`auto` 在没有 GPU 时会静默回落 CPU。

**Q：能远程访问吗？** 不能，也不打算支持：只监听回环地址，非回环地址拒绝启动。
