# 18 算法基线 + Top 8 搜索报告

## 范围

- 原计划 19 种算法
- `sklearn/previous` 跳过：当前 window=1，previous 需要 window≥2
- 实际测试 18 种
- 两指标门槛：
  - `verify_balanced_accuracy >= 0.54`
  - `test_accuracy >= 0.52`

## 基线结果

| 算法 | verify balanced | test accuracy |
|---|---:|---:|
| lightgbm/dart | 0.5355 | 0.4612 |
| sklearn/extra_trees | 0.5221 | 0.4965 |
| sklearn/gradient_boosting | 0.5220 | 0.4682 |
| lightgbm/gbdt | 0.5115 | 0.4565 |
| xgboost/gbdt | 0.5086 | 0.4824 |
| sklearn/random_forest | 0.5064 | 0.4965 |
| sklearn/logistic_regression | 0.5000 | 0.5294 |
| sklearn/mlp | 0.5000 | 0.5294 |
| sklearn/naive_bayes | 0.4952 | 0.5318 |
| sklearn/svm | 0.4945 | 0.5294 |
| sklearn/constant | 0.5000 | 0.5294 |
| torch/lstm | 0.5000 | 0.4706 |
| torch/gru | 0.5000 | 0.4706 |
| torch/transformer | 0.5000 | 0.4706 |
| torch/mamba | 0.5000 | 0.4706 |
| torch/xlstm | 0.5000 | 0.4706 |
| sklearn/knn | 0.4629 | 0.4965 |
| sklearn/decision_tree | 0.4523 | 0.4941 |

Top 8 搜了 bayesian + annealing，各 10 trials。

## Top 8 搜索结果

| 算法 | 最佳策略 | verify | test |
|---|---|---:|---:|
| sklearn/extra_trees | bayesian | 0.5500 | 0.4824 |
| xgboost/gbdt | bayesian | 0.5412 | 0.4871 |
| sklearn/random_forest | annealing | 0.5319 | 0.5129 |
| lightgbm/dart | annealing | 0.5369 | 0.4753 |
| sklearn/gradient_boosting | bayesian | 0.5279 | 0.5129 |
| lightgbm/gbdt | bayesian | 0.5271 | 0.5059 |
| sklearn/logistic_regression | annealing | 0.5071 | 0.4706 |
| sklearn/mlp | bayesian | 0.5000 | 0.5294 |

## 最终训练结果

最终工作区：

```text
autotune-all-final
```

| 算法 | verify | test |
|---|---:|---:|
| extra_trees | 0.5500 | 0.4824 |
| xgboost | 0.5412 | 0.4871 |
| random_forest | 0.5319 | 0.5129 |
| lightgbm/dart | 0.5369 | 0.4753 |
| gradient_boosting | 0.5279 | 0.5129 |
| lightgbm/gbdt | 0.5271 | 0.5059 |
| mlp | 0.5000 | 0.5294 |
| naive_bayes | 0.4952 | 0.5318 |

## 关键结论

没有任何模型同时满足：

```text
verify_balanced >= 0.54
test_accuracy >= 0.52
```

最接近的是：

- `random_forest`：0.5319 / 0.5129
- `gradient_boosting`：0.5279 / 0.5129
- `extra_trees`：0.5500 / 0.4824
- `xgboost`：0.5412 / 0.4871
- `mlp`：0.5000 / 0.5294

因此本轮没有提交投票模型，也没有修改预设。

## 当前工作区

保留：

```text
autotune-all-final
autotune-c-final
autotune-r01-s0
```

用户原有工作区未删除。

## 需要决断

1. 是否把门槛放宽到：
   - verify ≥ 0.52
   - test ≥ 0.50
   这样 random_forest / gradient_boosting 可以进入投票。

2. 还是继续做新一轮搜索：
   - 换 time / random 切分
   - 增加特征工程
   - 扩大搜索 trials

3. 还是保持两指标硬门槛，不提交投票。
