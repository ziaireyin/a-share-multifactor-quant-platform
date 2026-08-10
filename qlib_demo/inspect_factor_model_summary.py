"""
Combine single-factor IC, LightGBM gain importance, and split importance.
"""

from pathlib import Path
import pickle

import pandas as pd
import qlib
from qlib.constant import REG_CN
from qlib.tests.config import CSI300_GBDT_TASK
from qlib.utils import init_instance_by_config

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_DIR = SCRIPT_DIR.parent
MLRUNS_DIR = PROJECT_DIR / "mlruns"
EXPERIMENT_NAME = "workflow_demo"
PROVIDER_URI = "D:/量化/qlib_data/cn_data"
IC_PATH = SCRIPT_DIR / "factor_ic_positive.csv"
OUTPUT_PATH = SCRIPT_DIR / "factor_model_summary.csv"

pd.set_option("display.width", 260)
pd.set_option("display.max_rows", 120)
pd.set_option("display.max_columns", 30)
pd.set_option("display.precision", 6)


def read_text(path: Path) -> str:
    return path.read_text(encoding="utf-8", errors="ignore").strip()


def find_experiment_dir() -> Path:
    for meta_path in MLRUNS_DIR.glob("*/meta.yaml"):
        if f"name: {EXPERIMENT_NAME}" in read_text(meta_path):
            return meta_path.parent
    raise FileNotFoundError(f"未找到 MLflow experiment: {EXPERIMENT_NAME}")


def find_latest_run_dir(experiment_dir: Path) -> Path:
    run_dirs = [path for path in experiment_dir.iterdir() if (path / "artifacts" / "params.pkl").exists()]
    if not run_dirs:
        raise FileNotFoundError("未找到包含 params.pkl 的 run")
    return max(run_dirs, key=lambda path: path.stat().st_mtime)


def load_alpha158_feature_names() -> list[str]:
    qlib.init(provider_uri=PROVIDER_URI, region=REG_CN)
    dataset = init_instance_by_config(CSI300_GBDT_TASK["dataset"])
    feature_df = dataset.prepare("train", col_set="feature")
    return list(feature_df.columns)


def map_feature_name(feature: str, alpha158_names: list[str]) -> str:
    if feature.startswith("Column_"):
        try:
            idx = int(feature.split("_", 1)[1])
        except ValueError:
            return feature
        if 0 <= idx < len(alpha158_names):
            return alpha158_names[idx]
    return feature


def load_model_importance() -> pd.DataFrame:
    run_dir = find_latest_run_dir(find_experiment_dir())
    with open(run_dir / "artifacts" / "params.pkl", "rb") as file:
        model_wrapper = pickle.load(file)
    booster = model_wrapper.model
    alpha158_names = load_alpha158_feature_names()

    df = pd.DataFrame(
        {
            "feature_raw": booster.feature_name(),
            "split_importance": booster.feature_importance(importance_type="split"),
            "gain_importance": booster.feature_importance(importance_type="gain"),
        }
    )
    df["factor"] = df["feature_raw"].map(lambda name: map_feature_name(name, alpha158_names))
    df["gain_rank"] = df["gain_importance"].rank(ascending=False, method="min").astype(int)
    df["split_rank"] = df["split_importance"].rank(ascending=False, method="min").astype(int)
    total_gain = df["gain_importance"].sum()
    df["gain_ratio"] = df["gain_importance"] / total_gain
    return df


def main():
    importance = load_model_importance()
    ic = pd.read_csv(IC_PATH)
    ic = ic[["factor", "ic_mean", "icir", "positive_days_ratio", "count"]]
    ic["ic_rank"] = ic["ic_mean"].rank(ascending=False, method="min").astype(int)

    summary = importance.merge(ic, on="factor", how="left")
    summary["ic_is_positive"] = summary["ic_mean"] > 0
    summary["ic_rank_filled"] = summary["ic_rank"].fillna(len(summary) + 1)
    summary["composite_rank_score"] = summary["gain_rank"] + summary["split_rank"] + summary["ic_rank_filled"]
    summary["composite_rank"] = summary["composite_rank_score"].rank(ascending=True, method="min").astype(int)
    summary = summary.sort_values(["composite_rank", "gain_rank", "split_rank"]).reset_index(drop=True)

    columns = [
        "composite_rank",
        "factor",
        "ic_mean",
        "icir",
        "positive_days_ratio",
        "ic_rank",
        "gain_importance",
        "gain_ratio",
        "gain_rank",
        "split_importance",
        "split_rank",
        "ic_is_positive",
    ]
    summary[columns].to_csv(OUTPUT_PATH, encoding="utf-8-sig", index=False)

    print("综合排名前 50:")
    print(summary[columns].head(50).to_string(index=False))
    print(f"\n结果已保存: {OUTPUT_PATH}")

    print("\n三个维度都比较靠前的因子，筛选条件: IC正向且 IC/Gain/Split 都进入前50")
    strong = summary[(summary["ic_rank"] <= 50) & (summary["gain_rank"] <= 50) & (summary["split_rank"] <= 50)]
    print(strong[columns].sort_values(["gain_rank", "ic_rank"]).to_string(index=False))


if __name__ == "__main__":
    main()
