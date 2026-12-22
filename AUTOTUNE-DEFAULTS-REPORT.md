# 自动调参结果与默认值报告

## 方法

- 固定六种算法：
  - sklearn / logistic_regression
  - sklearn / random_forest
  - sklearn / gradient_boosting
  - lightgbm / gbdt
  - xgboost / gbdt
  - torch / lstm
- 每个试验创建独立 `autotune-*` 工作区
- 用用户数据：`02_csi300_daily.csv`
- 选择指标：验证集 `balanced_accuracy`
- 为避免随机种子碰运气，先做候选筛选，再对 5 组候选各跑 4 个固定种子：
  - 0
  - 42
  - 7
  - 2026
- 按 4 个种子的平均验证分数选最终配置
- 默认种子使用 **0**，不采用单次运气最好的种子

## 结果

最终配置来自候选 `trial=2`，按列切分：

```text
split          column
seed           0
mean verify    0.5682
mean test acc  0.5176
```

四个种子的结果：

| seed | verify balanced | test accuracy |
|---|---|---|
| 0 | 0.5678 | 0.5200 |
| 42 | 0.5671 | 0.5247 |
| 7 | 0.5689 | 0.5106 |
| 2026 | 0.5689 | 0.5153 |

虽然 seed=42 的测试准确率单次最高（0.5247），但没有把它作为默认值，避免依赖幸运种子。

## 工作区清理

最终只保留：

```text
autotune-r01-s0
```

删除的只是 `autotune-*` 工作区。

用户原有工作区未删除：

```text
default
experiment1
experiment2
experiment3
```

## 已写入前端默认值

文件：

```text
FakePurity/static/autotune-defaults.js
```

高级模式中默认生效：

- 切分方式：按列切分
- 切分列：`split`
- 验证集 / 测试集比例：0.15 / 0.15
- seed：0
- 六种算法的默认参数
- 批量训练默认勾选六种算法
- V3 预处理面板默认切分 / 比例 / seed
- V3 训练面板默认算法参数

用户仍然可以手动修改；修改后的值会覆盖默认值。

## 文件

```text
scripts/autotune_defaults.py
scripts/autotune_robust.py
autotune-results.json
autotune-robust-results.json
static/autotune-defaults.js
```

## 说明

- 默认种子固定为 0，不依赖单次随机结果
- 选优使用验证集，测试集只用于报告
- 没有删除任何用户已有工作区
- 没有修改 FakeDreamV2
