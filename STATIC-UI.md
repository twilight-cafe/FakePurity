# FakePurity 静态工作台整合

本目录在原有 FakePurity 后端之上，加入来自 V2 的静态工作台界面。
V2 目录没有被修改，原有 V2 程序继续可用。

## 运行

依赖 Python 3.11+，并安装：

Windows 一键启动（首次自动创建 venv 并安装依赖）：

```powershell
.\run_static.ps1
```

手动启动：

```bash
pip install -r python/requirements.txt
python launch_static.py
```

默认地址：

```text
http://127.0.0.1:8899/
```

数据目录：

```text
fd_data/
```

指定端口 / 数据目录：

```bash
set FAKEDREAM_PORT=8905
set FAKEDREAM_DATA_ROOT=D:\FakeDreamData
python launch_static.py
```

## 目录

```text
static/                 静态工作台，来自 V2，保持原视觉与动画
launch_static.py        启动静态工作台
python/                 FakePurity 后端
```

## 兼容层

`static/fd-api.js` 在浏览器侧完成：

- V2 `action=auto` 预处理 → FakePurity 显式流程链
- V2 `/showcase` → 新后端 `/history` + `/models` + `/inferences` 合成
- 新后端 `/v1/capabilities`
- 任务停止、数据集删除、settings
- 模型 `features` / `data_source` 兼容字段

现有页面、9 步流程、3D 动画没有更换。

## 新功能入口

高级页面内的整行入口：

```text
数据检查
高级预处理
全部训练参数
高级搜索
提交模式
高级推理
结果明细
```

抽屉中包含：

- 数据集预览、上传、删除
- 预处理 61 个步骤、5 种切分、流程 JSON
- 训练参数、批量算法、设备 / 线程、停止
- 7 种超参搜索、space、options、时间限制
- 5 种提交模式
- 权重、teacher forcing、滚动重训推理
- 工作区 settings 与后端能力

## 验证

- 旧 beginner 流程：示例 CSV → 自动预处理 → 训练 → 展示
- 旧 advanced 流程：按列 / 时间 / 随机切分
- 旧 showcase：历史曲线、模型对比、回放
- 新增 V3 抽屉：61 个预处理步骤目录、搜索空间、推理权重等
