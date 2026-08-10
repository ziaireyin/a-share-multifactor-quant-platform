# 实验结果说明

## Alpha158 + LightGBM 基准实验

实验脚本：`qlib_demo/workflow_demo.py`

### 配置

- 数据集：Qlib Alpha158
- 股票池：CSI300
- 模型：LightGBM 回归模型
- 策略：TopK-Dropout
- 持仓数量：Top 50
- 每日替换：5 只
- 回测区间：2017-01-01 至 2020-08-01
- 初始资金：100,000,000
- 交易成本：开仓 5bp，平仓 15bp，单笔最低 5 元

### LightGBM 参数

```python
learning_rate = 0.0421
max_depth = 8
num_leaves = 210
num_boost_round = 1000
early_stopping_rounds = 50
feature_fraction = 0.8879
```

训练中触发 early stopping，实际最佳迭代轮数约为 122。

### 信号分析

| 指标 | 数值 |
|---|---:|
| IC | 0.04993 |
| ICIR | 0.40117 |
| Rank IC | 0.05151 |
| Rank ICIR | 0.41965 |

解释：

- IC 衡量模型预测分数与未来收益之间的线性相关性。
- Rank IC 衡量模型预测排序与未来收益排序之间的相关性。
- 在日频横截面选股中，IC 接近 0.05 通常说明模型具有较稳定的正向预测能力。

### 回测表现

| 收益口径 | 年化收益 | 信息比率 | 最大回撤 |
|---|---:|---:|---:|
| benchmark return | 11.36% | 0.599 | -37.05% |
| excess return without cost | 17.37% | 1.974 | -5.73% |
| excess return with cost | 12.72% | 1.446 | -6.62% |

主要看 `excess return with cost`，因为它代表扣除交易成本后的策略相对基准超额收益。

## 小树参数实验

实验目标：降低模型复杂度，观察是否能减少过拟合并保持回测表现。

参数：

```python
max_depth = 6
num_leaves = 100
num_boost_round = 500
early_stopping_rounds = 50
```

结果：

| 指标 | 数值 |
|---|---:|
| IC | 0.05085 |
| Rank IC | 0.05272 |
| 年化超额收益（扣成本） | 11.68% |
| 信息比率 | 1.368 |
| 最大回撤 | -9.75% |

结论：小树模型信号指标略高，但组合回测收益和回撤表现不如基准模型。

## 因子筛选发现

结合以下三类指标：

- 单因子 IC 为正
- LightGBM gain importance 排名靠前
- LightGBM split importance 排名靠前

候选核心因子包括：

```text
RESI5, STD20, STD30, STD10, STD60, STD5,
BETA60, KLEN, HIGH0, RSV30, RSQR60, ROC5
```

这些因子体现了短中期波动率、趋势残差、K 线形态、反转和相对强弱等信息。
