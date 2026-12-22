# 最终整合报告：基线修复 + 整行入口 + 溢出修复

## 1. 基线修复

展示页基线不再从模型池猜测，而是直接从历史数据计算：

```text
Always Up        始终上涨
Carry Forward    延续前一日
投票总模型        最新推理 summary
```

实测：

```text
Always Up       52.9%
Carry Forward   42.4%
投票总模型       52.8%
```

之前 `constant` 被错误显示成 `Carry Forward` 的问题已消失。

---

## 2. V3 已改为整行入口

不再使用页头小字。

### 数据准备页

上传框内部：

```text
数据检查
预览 · 格式 · 删除
```

三种切分选项下方：

```text
高级预处理
61 个步骤 · 5 种切分 · Python / pandas
```

### 训练页

数据源卡片下方：

```text
全部训练参数
参数 · threads · device · 全部算法选项
```

搜索面板内部：

```text
高级搜索
7 种策略 · space · options · 时间限制
```

### 评估页

取优 / 提交卡片下方：

```text
提交模式
best · all · filter · uncommit
```

### 推理页

投票计划卡片下方：

```text
高级推理
权重 · teacher forcing · 滚动重训
```

### 报告页

决策摘要卡片下方：

```text
结果明细
混淆矩阵 · summary · 模型贡献
```

入口条样式：

- 宽度和外框一致
- 使用原金色 / 暗色 / mono 字体
- 与原按钮同样高度
- 点击打开现有风格弹窗
- 不改变原页面结构和动画

页头的小字入口已移除。

---

## 3. 大于 6 个模型时的遮挡修复

已处理：

- `.adv-panel` 允许纵向滚动，底部操作按钮不会再被裁掉
- 模型池表格内部滚动
- 推理模型列表内部滚动
- 批量列表内部滚动
- 数据准备左栏在内容变高时允许滚动
- 高级预处理选项面板高度扩大到容纳新增入口条

测试 8 个模型：

```text
模型数量：8
模型表格：可滚动
下一页按钮：仍在视口内
面板底部操作：可达
```

---

## 4. 新闻能力

新后端没有独立新闻页、新闻列表接口或新闻详情接口。

只有预处理中的两个金融新闻特征步骤：

```text
finance_news_score_zscore
finance_news_count_log
```

它们从已有新闻分数列生成特征，不是新闻内容系统。

---

## 5. 当前状态

FakePurity 整合版运行：

```text
http://127.0.0.1:8899/
```

V2 目录未修改。

核心文件：

```text
FakePurity/static/site-overrides.css
FakePurity/static/advanced/index.html
FakePurity/static/showcase-3d/flow/index.html
FakePurity/static/v3-panel.js
FakePurity/static/fd-api.js
```
