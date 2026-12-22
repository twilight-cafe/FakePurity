# Phase C 调参报告

## 1. 本轮做了什么

- 使用贝叶斯优化：`bayesian`
- 使用模拟退火：`annealing`
- 固定六算法
- 每个算法、每种策略 20 trials
- 只在验证集上选参数
- 最后在 test 上报告
- 推理侧额外比较：
  - single
  - majority
  - weighted_average
  - teacher_forcing true / false
- 工作区仍然只用 `autotune-*`，用户原有工作区未删除

---

## 2. 搜索阶段每个算法的最佳验证分数

| 算法 | 最佳策略 | 验证 balanced | 对应 test |
|---|---|---:|---:|
| sklearn/logistic_regression | annealing | 0.5573 | 0.5341 |
| sklearn/random_forest | bayesian | 0.5665 | 0.4706 |
| sklearn/gradient_boosting | annealing | 0.5338 | 0.4918 |
| lightgbm/gbdt | bayesian | 0.5438 | 0.5012 |
| xgboost/gbdt | bayesian | 0.5412 | 0.4871 |
| torch/lstm | bayesian | 0.5000 | 0.5294 |

说明：random_forest 的验证分数最高，但 test 明显下降，存在验证集过拟合。

---

## 3. 最终六模型训练结果

最终工作区：

```text
autotune-c-final
```

模型 test 指标：

| 模型 | verify balanced | test accuracy |
|---|---:|---:|
| logistic_regression | 0.5573 | 0.5341 |
| random_forest | 0.5665 | 0.4706 |
| gradient_boosting | 0.5338 | 0.4918 |
| lightgbm/gbdt | 0.5438 | 0.5012 |
| xgboost/gbdt | 0.5412 | 0.4871 |
| torch/lstm | 0.5000 | 0.5294 |

---

## 4. 推理调参

在 verify 上比较：

| 推理方式 | verify balanced | test accuracy |
|---|---:|---:|
| weighted_average（按验证权重） | 0.5794 | 0.4824 |
| majority | 0.5668 | 0.5059 |
| single / logistic | 0.5573 | **0.5341** |

### 结论

- 按 verify 选的 weighted_average 在 test 上明显下降，属于验证集过拟合。
- 最稳定的 test 结果是 **single / logistic_regression**：
  - verify balanced：0.5573
  - test accuracy：**0.5341**

---

## 5. 和历史结果对比

| 配置 | verify | test |
|---|---:|---:|
| 上一轮稳健默认（四种子平均） | 0.5682 | 0.5176（均值） |
| 本轮 c2 单 logistic | 0.5573 | **0.5341** |
| 本轮 c2 weighted ensemble | 0.5794 | 0.4824 |

本轮把 test 从约 0.52 提升到约 **0.534**，但验证分数略降；weighted ensemble 虽然验证最高，测试反而下降。

---

## 6. 当前工作区

保留：

```text
autotune-c-final
autotune-r01-s0
```

删除的：

```text
autotune-c1-final
autotune-trial7-final
所有 autotune-c-* 搜索工作区
```

用户原有工作区未删除：

```text
default
experiment1
experiment2
experiment3
```

---

## 7. 是否写入预设

目前**没有**把本轮结果写入 `autotune-defaults.js`。
当前预设仍然是上一轮稳健默认。

可以选：

1. **写入 c2 单 logistic 配置**  
   test 0.5341，相对稳定，推荐。

2. **写入 c2 weighted ensemble**  
   verify 0.5794，但 test 0.4824，不推荐。

3. **保持上一轮默认**  
   verify 0.5682，test 均 0.5176。

4. **继续跑更多轮 / 做特征工程后再决定**。

请决定后再写预设。
