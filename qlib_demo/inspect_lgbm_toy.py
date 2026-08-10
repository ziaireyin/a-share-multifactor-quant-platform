"""
LightGBM 极简模拟版
===================
不用 qlib，不拉数据，只模拟:
  1. 10 只股票 × 20 天 × 158 个因子
  2. 构造一个真实 label
  3. 训练 5 棵树
  4. 查看每轮误差和预测结果
"""

import numpy as np
import pandas as pd
import lightgbm as lgb

np.random.seed(42)
pd.set_option("display.width", 180)
pd.set_option("display.max_columns", 12)
pd.set_option("display.precision", 4)

print("=" * 80)
print("1. 模拟 qlib Alpha158 的训练表")
print("=" * 80)

stocks = [f"STK{i:03d}" for i in range(10)]
dates = pd.date_range("2020-01-01", periods=20, freq="B")
index = pd.MultiIndex.from_product([stocks, dates], names=["instrument", "datetime"])

factor_names = [f"alpha_{i:03d}" for i in range(158)]
X = pd.DataFrame(np.random.normal(0, 1, size=(len(index), 158)), index=index, columns=factor_names)

true_label = (
    0.03 * X["alpha_000"]
    - 0.02 * X["alpha_001"]
    + 0.01 * X["alpha_010"]
    + np.random.normal(0, 0.01, size=len(X))
)
y = pd.Series(true_label, index=index, name="LABEL0")

qlib_like_df = pd.concat({"feature": X, "label": y.to_frame()}, axis=1)
print("qlib 风格 DataFrame 前 5 行:")
print(qlib_like_df.head())
print()
print(f"整张表 shape: {qlib_like_df.shape}")
print(f"feature shape: {qlib_like_df['feature'].shape}")
print(f"label shape: {qlib_like_df['label'].shape}")
print()

print("=" * 80)
print("2. 切分 train / valid")
print("=" * 80)
train_mask = qlib_like_df.index.get_level_values("datetime") <= dates[13]
valid_mask = ~train_mask

train_df = qlib_like_df.loc[train_mask]
valid_df = qlib_like_df.loc[valid_mask]

x_train = train_df["feature"]
y_train = np.squeeze(train_df["label"].values)
x_valid = valid_df["feature"]
y_valid = np.squeeze(valid_df["label"].values)

print(f"x_train: {x_train.shape}, y_train: {y_train.shape}")
print(f"x_valid: {x_valid.shape}, y_valid: {y_valid.shape}")
print()
print("前 3 行、前 8 个因子:")
print(x_train.iloc[:3, :8])
print()
print("前 10 个真实 label:")
print(pd.Series(y_train, index=x_train.index).head(10))
print()

print("=" * 80)
print("3. 转成 LightGBM Dataset")
print("=" * 80)
lgb_train = lgb.Dataset(x_train.values, label=y_train, feature_name=factor_names)
lgb_valid = lgb.Dataset(x_valid.values, label=y_valid, feature_name=factor_names)
print("LightGBM 实际吃进去的是 numpy 矩阵:")
print(f"x_train.values.shape = {x_train.values.shape}")
print(f"y_train.shape = {y_train.shape}")
print()

print("=" * 80)
print("4. 训练 5 棵树")
print("=" * 80)
params = {
    "objective": "mse",
    "learning_rate": 0.2,
    "num_leaves": 4,
    "min_data_in_leaf": 5,
    "verbosity": -1,
    "num_threads": 1,
}

booster = lgb.train(
    params,
    lgb_train,
    num_boost_round=5,
    valid_sets=[lgb_train, lgb_valid],
    valid_names=["train", "valid"],
    callbacks=[lgb.log_evaluation(period=1)],
)
print()
print(f"训练完成，树数量: {booster.num_trees()}")
print()

print("=" * 80)
print("5. 看预测结果")
print("=" * 80)
pred = booster.predict(x_valid.values)
compare = pd.DataFrame(
    {
        "pred_score": pred,
        "true_label": y_valid,
        "error": y_valid - pred,
    },
    index=x_valid.index,
)
print(compare.head(12))
print()
print("预测统计:")
print(compare.describe())
print()

print("=" * 80)
print("6. 看 LightGBM 认为哪些因子重要")
print("=" * 80)
importance = pd.Series(booster.feature_importance(importance_type="gain"), index=factor_names)
print(importance.sort_values(ascending=False).head(10))
print()
print("注意：我们故意让 label 主要由 alpha_000、alpha_001、alpha_010 决定，所以它们通常会排前面。")
print("=" * 80)
