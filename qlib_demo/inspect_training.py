"""
LightGBM 轻量版训练数据观察脚本
================================
只抽取很小一段数据，帮助理解:
  1. qlib 的 Alpha158 特征表长什么样
  2. feature / label 是怎么分开的
  3. LightGBM 吃进去的数据矩阵是什么样
  4. 少量样本训练后预测值长什么样
"""

import os
import numpy as np
import pandas as pd
import lightgbm as lgb
import qlib
from qlib.constant import REG_CN
from qlib.data.dataset.handler import DataHandlerLP
from qlib.tests.config import CSI300_GBDT_TASK
from qlib.utils import init_instance_by_config

os.environ["NUMEXPR_MAX_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"

provider_uri = "D:/量化/qlib_data/cn_data"
qlib.init(provider_uri=provider_uri, region=REG_CN)

pd.set_option("display.width", 200)
pd.set_option("display.max_columns", 12)
pd.set_option("display.precision", 4)

print("=" * 80)
print("1. 创建 Dataset 和 LGBModel")
print("=" * 80)
dataset = init_instance_by_config(CSI300_GBDT_TASK["dataset"])
model = init_instance_by_config(CSI300_GBDT_TASK["model"])
print("dataset.segments:")
print(dataset.segments)
print()
print("LightGBM 参数:")
print(model.params)
print()

print("=" * 80)
print("2. 只抽一个很小的训练窗口")
print("=" * 80)
small_train = dataset.prepare(slice("2008-01-02", "2008-01-10"), col_set=["feature", "label"], data_key=DataHandlerLP.DK_L)
small_valid = dataset.prepare(slice("2014-01-02", "2014-01-10"), col_set=["feature", "label"], data_key=DataHandlerLP.DK_L)

print(f"small_train shape: {small_train.shape}")
print(f"small_valid shape: {small_valid.shape}")
print()

print("small_train 前 5 行:")
print(small_train.head())
print()

print("=" * 80)
print("3. 拆成 X 特征矩阵 和 y 标签")
print("=" * 80)
x_train = small_train["feature"]
y_train = np.squeeze(small_train["label"].values)
x_valid = small_valid["feature"]
y_valid = np.squeeze(small_valid["label"].values)

print(f"x_train shape: {x_train.shape}")
print(f"y_train shape: {y_train.shape}")
print(f"x_valid shape: {x_valid.shape}")
print(f"y_valid shape: {y_valid.shape}")
print()

print("前 3 行、前 10 个因子:")
print(x_train.iloc[:3, :10])
print()
print("前 10 个标签:")
print(pd.Series(y_train, index=x_train.index).head(10))
print()

print("=" * 80)
print("4. 转成 LightGBM 专用 Dataset")
print("=" * 80)
lgb_train = lgb.Dataset(x_train.values, label=y_train, free_raw_data=False)
lgb_valid = lgb.Dataset(x_valid.values, label=y_valid, free_raw_data=False)
print(f"LightGBM 看到的训练矩阵: {x_train.values.shape}")
print(f"LightGBM 看到的验证矩阵: {x_valid.values.shape}")
print()

print("=" * 80)
print("5. 只训练 5 棵树，看每轮误差")
print("=" * 80)
params = dict(model.params)
params["num_threads"] = 1
booster = lgb.train(
    params,
    lgb_train,
    num_boost_round=5,
    valid_sets=[lgb_train, lgb_valid],
    valid_names=["train", "valid"],
    callbacks=[lgb.log_evaluation(period=1)],
)
print()
print(f"训练完成，实际树数量: {booster.num_trees()}")
print()

print("=" * 80)
print("6. 用这 5 棵树预测前 10 个样本")
print("=" * 80)
pred = booster.predict(x_valid.values)
pred_s = pd.Series(pred, index=x_valid.index, name="pred_score")
label_s = pd.Series(y_valid, index=x_valid.index, name="true_label")
compare = pd.concat([pred_s, label_s], axis=1)
print(compare.head(10))
print()
print("预测值统计:")
print(compare.describe())
print()

print("=" * 80)
print("完成：这就是 qlib -> feature/label -> LightGBM -> pred 的最小版流程")
print("=" * 80)
