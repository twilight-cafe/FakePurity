# 基线修复与 V3 原生融入报告

## 一、基线修复

### 问题

展示页把 `Always Up` 基线错误显示成 `Carry Forward`。

### 修复

展示页不再从模型池猜测基线，而是直接从当前工作区的历史数据计算：

```text
Always Up
  测试集每一行都预测上涨

Carry Forward
  预测上一行的标签

投票总模型
  使用最新推理结果的 summary
```

同时删除了“没有基线时拿普通模型冒充”的逻辑。

### 验证

测试工作区结果：

```text
Always Up       52.9%
Carry Forward   42.4%
投票总模型       52.8%
```

基线的三栏布局、动画、配色全部保持原样。

修改文件：

```text
FakePurity/static/fd-api.js
```

---

## 二、V3 已融入现有页面

不再只有右上角隐藏入口。现在在原页面中添加了同风格的小按钮。

### 数据准备页

顶栏新增：

```text
数据检查
高级预处理
```

位置：原数据准备页顶栏，与原有步骤条共用同一视觉。

### 训练页

- 数据源卡片：`高级预处理`
- 参数塔：`全部参数`
- 搜索面板：`高级搜索`

### 评估页

- 取优 / 提交卡片：`提交模式`

### 推理页

- 投票计划卡片：`高级推理`

### 报告页

- 决策摘要卡片：`结果明细`

### 统一入口

高级模式右上角仍保留：

```text
V3 高级选项
```

这些按钮打开同一个现有风格弹窗，不改变页面结构。

### 视觉与动画

- 原 9 步流程不变
- 原 3D 动画不变
- 原按钮位置不变
- 只追加文字按钮
- 弹窗沿用现有 `search-debug` 样式与色板
- 不引入新组件库

---

## 三、V3 弹窗内容

弹窗包含 7 个区块：

```text
数据
预处理
训练
搜索
提交
推理
设置
```

### 数据

- 多格式上传
- 文件列表
- 数据集预览
- 删除数据集

### 预处理

- 61 个内置步骤
- 步骤链添加/移除
- 5 种切分
- split assign
- schema
- label / ids / ignored
- on_unknown / unknown_value
- max_rows / delimiter / null_token / kind
- run / plan

### 训练

- library / algorithm
- 全部参数 JSON
- seed / threads / device
- 批量 algorithms
- 算法目录
- 停止最近训练

### 搜索

- 7 种策略
- trials / metric
- space / options / time_limit_seconds
- seed / threads / device
- 停止搜索

### 提交

- hashes
- best
- all
- filter
- uncommit

### 推理

- 交接库 / 文件
- model hashes
- voting strategy
- weights
- teacher_forcing
- retrain_every_days
- include_train / include_verify
- 停止推理

### 设置

- 读取 / 保存 workspace settings
- 查看后端 capabilities

---

## 四、新闻页检查

新后端没有独立新闻页、新闻列表接口或新闻详情接口。

只有预处理中的两个金融新闻特征步骤：

```text
finance_news_score_zscore
finance_news_count_log
```

它们是从已有新闻分数列生成特征，不是新闻内容系统。

如果要做新闻页，需要另外新增新闻数据源和后端接口。

---

## 五、当前状态

FakePurity 已在 8899 运行：

```text
http://127.0.0.1:8899/
```

V3 按钮已出现在现有页面中；基线修复已生效。

V2 目录没有修改。
