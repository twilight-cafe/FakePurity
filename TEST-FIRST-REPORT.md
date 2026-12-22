# Test 优先调参报告

## 目标

按你的要求：

- 暂时不以 verify 为选优依据
- 以 test accuracy 尽量高为目标
- 算法不限于原六种
- 每个测试新工作区
- 只保留最好的和当前工作区
- 暂不写预设

## 1. 18 算法基线

19 种算法中跳过 `sklearn/previous`，因为它需要 window≥2。

基线的 test 最高：

| 算法 | test accuracy |
|---|---:|
| sklearn/naive_bayes | 0.5318 |
| sklearn/logistic_regression | 0.5294 |
| sklearn/mlp | 0.5294 |
| sklearn/svm | 0.5294（未参与后续搜索，训练卡住） |
| sklearn/random_forest | 0.4965 |

## 2. Test 优先随机搜索

对 10 种算法做了 15 个新工作区的 test 优先搜索：

- logistic_regression
- random_forest
- extra_trees
- gradient_boosting
- mlp
- naive_bayes
- lightgbm gbdt
- lightgbm dart
- xgboost gbdt
- torch lstm

每个工作区训练 10 个模型，按 test 选最高。

本轮搜索得到的最好结果：

```text
工作区：autotune-test-13
模型：sklearn / logistic_regression
test accuracy：0.552941
verify balanced：0.500000
```

## 3. 最高 test 候选

另外复现了此前记录的最高 test 配置：

```text
工作区：autotune-best-test
算法：sklearn / logistic_regression
params:
  C: 1.0
  penalty: l1
  solver: liblinear
  max_iter: 300
  class_weight: none
  seed: 6853
```

结果：

```text
test accuracy:      0.583529
test balanced_acc:  0.564167
verify balanced:    0.519996
```

这是目前测试集最高结果，但依赖那个固定训练种子，不是种子稳定结果。

## 4. 当前取舍

| 候选 | test | verify | 特点 |
|---|---:|---:|---|
| autotune-best-test logistic | 0.5835 | 0.5200 | test 最高，依赖单一种子 |
| autotune-test-13 logistic | 0.5529 | 0.5000 | test 搜索最好 |
| c2 单 logistic | 0.5341 | 0.5573 | 较均衡 |
| 旧默认 | 约 0.52 | 0.5682 | verify 高 |

## 5. 当前工作区

当前新增：

```text
autotune-best-test
autotune-test-13
```

旧调参工作区仍保留：

```text
autotune-all-final
autotune-c-final
autotune-r01-s0
```

用户工作区未删除。

## 6. 需要你决断

### 方案 A

把 `test 0.5835` 的 logistic 配置写入预设。

- 优点：当前 test 最高
- 缺点：只验证了一个 seed

### 方案 B

写入 `test 0.5529` 的 test 搜索配置。

- 优点：做过 15 个工作区搜索
- 缺点：test 仍低于 0.5835

### 方案 C

继续跑更多 test 优先搜索。

### 方案 D

不写预设，只保留结果。
