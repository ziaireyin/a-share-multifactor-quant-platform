"""
Inspect single-factor IC for Alpha158 factors.
"""

import os

import pandas as pd
import qlib
from qlib.constant import REG_CN
from qlib.tests.config import CSI300_GBDT_TASK
from qlib.utils import init_instance_by_config

os.environ["NUMEXPR_MAX_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"

PROVIDER_URI = "D:/量化/qlib_data/cn_data"
SEGMENT = "test"

pd.set_option("display.width", 220)
pd.set_option("display.max_rows", 200)
pd.set_option("display.max_columns", 20)
pd.set_option("display.precision", 6)


def calc_factor_ic(feature: pd.Series, label: pd.Series) -> pd.Series:
    data = pd.concat([feature.rename("factor"), label.rename("label")], axis=1).dropna()
    return data.groupby(level="datetime", group_keys=False).apply(lambda df: df["factor"].corr(df["label"]))


def main():
    qlib.init(provider_uri=PROVIDER_URI, region=REG_CN)
    dataset = init_instance_by_config(CSI300_GBDT_TASK["dataset"])

    print(f"正在准备 {SEGMENT} 数据...")
    df = dataset.prepare(SEGMENT, col_set=["feature", "label"])
    features = df["feature"]
    label = df["label"].iloc[:, 0]
    print(f"样本 shape: {df.shape}")
    print(f"因子数量: {features.shape[1]}")

    rows = []
    for i, factor_name in enumerate(features.columns, start=1):
        ic_series = calc_factor_ic(features[factor_name], label)
        ic_series = ic_series.dropna()
        if ic_series.empty:
            continue
        ic_mean = ic_series.mean()
        ic_std = ic_series.std()
        rows.append(
            {
                "factor": factor_name,
                "ic_mean": ic_mean,
                "ic_std": ic_std,
                "icir": ic_mean / ic_std if ic_std != 0 else float("nan"),
                "positive_days_ratio": (ic_series > 0).mean(),
                "count": ic_series.count(),
            }
        )
        if i % 20 == 0:
            print(f"已计算 {i}/{features.shape[1]} 个因子")

    result = pd.DataFrame(rows)
    positive = result[result["ic_mean"] > 0].sort_values("ic_mean", ascending=False).reset_index(drop=True)
    positive.index = positive.index + 1

    print("\n正向因子 IC 均值排名：")
    print(positive.to_string())
    print(f"\n正向因子数量: {len(positive)} / {len(result)}")

    output_path = os.path.join(os.path.dirname(__file__), "factor_ic_positive.csv")
    positive.to_csv(output_path, encoding="utf-8-sig", index_label="rank")
    print(f"结果已保存: {output_path}")


if __name__ == "__main__":
    main()
