# FakeDream 实现报告

## 一、工作区是怎么区分的

### 核心技术

```text
WorkspacePaths
WorkspaceService
Layout
meta/workspace.json
meta/fakedream.db
preprocessed/handoff.sqlite
sessionStorage / localStorage
```

### 通俗解释

一个工作区就是一个独立文件夹：

```text
fd_data/workspaces/<name>/
├── data/             上传的原始数据
├── preprocessed/     预处理后的 handoff.sqlite
├── models/           模型文件
├── evaluations/      评估文件
├── infer/            推理输入和结果
├── log/              任务日志
└── meta/             工作区元数据和数据库
```

不同工作区之间默认不共享数据、模型和数据库。

前端通过：

```text
sessionStorage["fd.workspace"]
localStorage["fd.workspace"]
```

记住当前工作区名，再用 API：

```text
/v1/workspaces
/v1/workspaces/:name
/v1/command
```

创建、切换和读取工作区。

后端 `WorkspacePaths` 把工作区名映射成具体目录；
`WorkspaceService` 负责创建、复制、删除和检查工作区。

模型训练时会记录 `applied_job`，也就是它使用的预处理任务。
如果之后重新预处理，交接库的 `source_job` 会变化；
推理时会检查两者是否一致，避免旧模型混入新数据。

---

## 二、模型投票是怎么实现的

### 核心技术

```text
infer runner
model_hashes
voting_strategy
single
majority
weighted_average
weights
label-name voting
```

### 通俗解释

投票就是多个模型对同一行数据各给一个答案，再合并成一个答案。

支持三种：

```text
single            只使用第一个模型
majority          多数票
weighted_average  加权投票
```

每个模型输出的是**标签名**（例如 up / down），
而不是类编号，避免不同模型的 0/1 顺序不同导致误合并。

加权投票会读取：

```text
weights
```

权重可以按列表或 `{hash: weight}` 给出。

推理入口：

```text
/infer/runner.py
```

里面负责：

- 加载模型
- 读取输入
- 逐行预测
- 按 `model_hashes` 收集每个模型的预测
- `vote()` 合并预测
- 写入 `infer/result/*.csv`

前端在：

```text
static/advanced/advanced.js
```

维护：

```text
state.voteHashes
voting_strategy
```

即“哪些模型参战”和“怎么投票”。

同一批模型还必须使用同一套预处理 recipe；
否则后端拒绝它们一起投票。

---

## 三、模型选优是怎么实现的

### 核心技术

```text
train/trainer.py
metrics: verify / test
hyper-search
bayesian
annealing
is_best
commit mode
```

### 通俗解释

模型选优分三层：

### 1. 训练时算指标

每次训练会记录：

```text
train metrics
verify metrics
test metrics
```

其中 verify 用来挑选，test 用来最终报告。

### 2. 超参搜索选参数

```text
hyper-search
```

按指定策略寻找验证集表现更好的参数：

```text
random
grid
bayesian
annealing
annealing-multi
perpetual-csa
quantum-annealing
```

搜索结果会标记：

```text
is_best = true
```

表示这是该算法的搜索赢家。

### 3. 提交时选择模型

`commit` 支持：

```text
hashes      手动 hash
best        每个算法的最佳模型
all         全部模型
filter      按表达式筛选
uncommit    撤回
```

`mode=best` 时会优先选搜索赢家，再比较验证准确率。

前端在：

```text
static/advanced/advanced.js
```

维护：

- 模型候选池
- 当前选中的模型 hash
- 手动 / 条件 / Top N 选优
- 提交按钮

---

## 四、前端使用的技术

### 实际交付的静态前端

```text
HTML5
CSS3
原生 JavaScript
Fetch API
NDJSON 事件流
Canvas 2D
SVG
CSS 3D transform
CSS animation / keyframes
sessionStorage / localStorage
```

### 通俗解释

- **HTML5**：页面骨架
- **CSS3**：暗色面板、金色边框、字体和布局
- **原生 JavaScript**：不依赖 React/Vue，直接操作 DOM
- **Fetch API**：调用本地 Python 后端
- **NDJSON**：后端 `/v1/events` 一行一个事件的进度流
- **Canvas 2D**：Epoch 环、重力场、参数塔、闸门、流水线脊
- **SVG**：展示页曲线图
- **CSS 3D transform**：工作区立方体、3D 交易日切片
- **CSS animation**：页面进入、切片展开、进度和结算动画
- **sessionStorage/localStorage**：记住工作区和界面状态

### 项目里还有 React 控制台

FakePurity 仓库里另有一套：

```text
React 18
Vite
TypeScript
Ant Design
React Router
fakedream-sdk
```

但它不是当前交付的 V2 静态工作台；当前实际使用的是 `FakePurity/static/` 下的原生静态前端。

---

## 五、关键文件

```text
python/fakedream/layout.py             工作区目录结构
python/fakedream/core.py               工作区服务
python/fakedream/commands/handlers.py  train / commit / infer 命令
python/fakedream/infer/runner.py       推理与投票
python/fakedream/train/trainer.py      训练与指标
python/fakedream/search/runner.py      超参搜索
static/fd-api.js                       前端 API 客户端
static/advanced/advanced.js            高级模式/模型池/提交
static/showcase/showcase.js            展示页
```
