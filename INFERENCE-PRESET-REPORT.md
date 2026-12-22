# 推理报错修复 + V3 预设报告

## 1. 推理报错原因

报错：

```text
model 'b48fadd2e23e' was trained with a different preprocessing recipe
```

原因：

- 当前工作区先做了一次预处理 A
- 在 A 上训练并提交了模型 b48fadd2
- 后来又重新做了一次预处理 B
- 交接库已经变成 B
- b48fadd2 仍然处于已提交状态
- 新后端会校验模型训练时的预处理 recipe
- 旧模型和当前交接库不一致，所以推理直接拒绝

这不是模型文件损坏，也不是推理算法失败。

## 修复

前端模型池增加当前 handoff 的 `source_job` 检查：

```text
model.applied_job !== handoff.source_job
```

不一致的模型不再出现在：

- 推理模型列表
- 投票计划
- 可提交模型选择

因此不会再拿旧预处理模型去推理。

当前最佳工作区 `autotune-r01-s0` 已重新提交与当前预处理一致的模型：

```text
733bf3ae...
```

并撤回旧模型：

```text
b48fadd2...
```

实测推理：

```text
scored 425 row(s)
voting: majority
无报错
```

以后如果再次重新预处理，旧模型会自动隐藏；提交新模型后即可推理。

---

## 2. V3 预设按钮

在 V3 弹窗中加入：

```text
预设 PRESET
  [最佳]
  [默认]
```

### 最佳

来自四种子稳健自动调参结果：

```text
split: column
seed: 0
六算法参数：autotune-r01-s0
```

选择后自动填入：

- 预处理切分方式 / 列 / 比例 / seed
- 训练 seed
- 六算法批量默认参数
- 单算法默认参数

### 默认

恢复原始默认：

```text
split: column
seed: 42
算法参数：后端默认 {}
```

### 位置

- V3 弹窗顶部
- 与现有标签页、按钮同一风格
- 不改变原页面动画

实测：

```text
最佳：seed=0，C=0.3 / penalty=l1 / solver=liblinear ...
默认：seed=42，params={}
```

---

## 3. 其他同步修复

- 高级训练默认 seed 和六算法参数已接入
- 批量训练默认勾选六种算法
- V3 预处理/训练默认值已写入
- 模型数量超过 6 个时表格内部滚动
- 底部下一页按钮不再被裁掉
- 入口改为页面内整行条
- 基线继续显示 Always Up / Carry Forward / 投票总模型

---

## 4. 当前状态

```text
http://127.0.0.1:8899/
```

建议刷新：

```text
Ctrl + F5
```

核心文件：

```text
FakePurity/static/advanced/advanced.js
FakePurity/static/v3-panel.js
FakePurity/static/autotune-defaults.js
FakePurity/scripts/autotune_robust.py
```
