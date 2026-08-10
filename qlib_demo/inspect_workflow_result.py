"""
Inspect the latest Qlib workflow_demo result.

This script reads the latest MLflow/Qlib run artifacts and prints:
1. LightGBM trained tree count
2. Top feature importance
3. Prediction and label samples
4. IC / Rank IC summary
5. Portfolio backtest summary
"""

from pathlib import Path
import pickle
import sys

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

pd.set_option("display.width", 220)
pd.set_option("display.max_columns", 20)
pd.set_option("display.precision", 6)


def read_text(path: Path) -> str:
    return path.read_text(encoding="utf-8", errors="ignore").strip()


def load_pickle(path: Path):
    with path.open("rb") as f:
        return pickle.load(f)


def find_experiment_dir() -> Path:
    candidates = []
    for meta in MLRUNS_DIR.glob("*/meta.yaml"):
        text = read_text(meta)
        if f"name: {EXPERIMENT_NAME}" in text or f"name: '{EXPERIMENT_NAME}'" in text or f'name: "{EXPERIMENT_NAME}"' in text:
            candidates.append(meta.parent)
    if not candidates:
        raise FileNotFoundError(f"未找到 experiment: {EXPERIMENT_NAME}，请先运行 workflow_demo.py")
    return max(candidates, key=lambda p: p.stat().st_mtime)


def find_latest_run_dir(experiment_dir: Path) -> Path:
    run_dirs = []
    for child in experiment_dir.iterdir():
        meta = child / "meta.yaml"
        artifacts = child / "artifacts"
        if child.is_dir() and meta.exists() and artifacts.exists():
            run_dirs.append(child)
    if not run_dirs:
        raise FileNotFoundError(f"未找到 run 目录: {experiment_dir}")
    return max(run_dirs, key=lambda p: p.stat().st_mtime)


def artifact_path(run_dir: Path, *parts: str) -> Path:
    return run_dir / "artifacts" / Path(*parts)


def print_section(title: str):
    print("\n" + "=" * 90)
    print(title)
    print("=" * 90)


def load_alpha158_feature_names():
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


def inspect_model(model_path: Path):
    print_section("1. LightGBM 模型")
    if not model_path.exists():
        print(f"未找到模型文件: {model_path}")
        return

    model_wrapper = load_pickle(model_path)
    booster = getattr(model_wrapper, "model", None)
    if booster is None:
        print("params.pkl 中没有找到 model_wrapper.model")
        return

    print("LightGBM 参数:")
    print(getattr(model_wrapper, "params", "<无 params 属性>"))

    if hasattr(booster, "num_trees"):
        print(f"\n实际训练树数量: {booster.num_trees()}")
    if hasattr(booster, "best_iteration"):
        print(f"best_iteration: {booster.best_iteration}")

    feature_names = booster.feature_name() if hasattr(booster, "feature_name") else []
    if not feature_names:
        print("未读取到 feature_name")
        return

    try:
        alpha158_names = load_alpha158_feature_names()
    except Exception as exc:
        print(f"读取 Alpha158 真实因子名失败，将只显示 LightGBM 原始列名: {exc}")
        alpha158_names = []

    importance_df = pd.DataFrame(
        {
            "feature": feature_names,
            "alpha158_feature": [map_feature_name(name, alpha158_names) for name in feature_names],
            "split_importance": booster.feature_importance(importance_type="split"),
            "gain_importance": booster.feature_importance(importance_type="gain"),
        }
    )
    importance_df["gain_importance"] = importance_df["gain_importance"].round(6)

    total_features = len(importance_df)
    used_by_split = (importance_df["split_importance"] > 0).sum()
    used_by_gain = (importance_df["gain_importance"] > 0).sum()
    unused = ((importance_df["split_importance"] == 0) & (importance_df["gain_importance"] == 0)).sum()
    total_gain = importance_df["gain_importance"].sum()

    print("\n特征使用统计:")
    print(f"输入模型的因子总数: {total_features}")
    print(f"split_importance > 0 的因子数: {used_by_split}")
    print(f"gain_importance > 0 的因子数: {used_by_gain}")
    print(f"完全未被使用的因子数: {unused}")

    print("\n累计 gain 占比:")
    sorted_by_gain = importance_df.sort_values("gain_importance", ascending=False).reset_index(drop=True)
    for topn in [5, 10, 20, 30, 50, 80, 100, total_features]:
        topn = min(topn, total_features)
        gain_ratio = sorted_by_gain.head(topn)["gain_importance"].sum() / total_gain if total_gain != 0 else float("nan")
        print(f"前 {topn:>3} 个因子累计 gain 占比: {gain_ratio:.2%}")

    print("\n按 gain 排名前 30 个因子:")
    print(importance_df.sort_values("gain_importance", ascending=False).head(30).to_string(index=False))

    print("\n按 split 排名前 30 个因子:")
    print(importance_df.sort_values("split_importance", ascending=False).head(30).to_string(index=False))


def inspect_signal(pred_path: Path, label_path: Path):
    print_section("2. 预测 pred.pkl 与真实 label.pkl")
    if pred_path.exists():
        pred = load_pickle(pred_path)
        print(f"pred shape: {getattr(pred, 'shape', None)}")
        print(pred.head(10))
        if isinstance(pred, (pd.Series, pd.DataFrame)):
            print("\npred 描述统计:")
            print(pred.describe())
    else:
        print(f"未找到: {pred_path}")

    if label_path.exists():
        label = load_pickle(label_path)
        print(f"\nlabel shape: {getattr(label, 'shape', None)}")
        print(label.head(10))
        if isinstance(label, (pd.Series, pd.DataFrame)):
            print("\nlabel 描述统计:")
            print(label.describe())
    else:
        print(f"未找到: {label_path}")


def inspect_ic(ic_path: Path, ric_path: Path):
    print_section("3. IC / Rank IC")
    if ic_path.exists():
        ic = load_pickle(ic_path)
        print(f"IC count: {ic.count()}")
        print(f"IC mean:  {ic.mean():.6f}")
        print(f"IC std:   {ic.std():.6f}")
        print(f"ICIR:     {ic.mean() / ic.std():.6f}")
        print("\nIC 前 10 行:")
        print(ic.head(10))
    else:
        print(f"未找到: {ic_path}")

    if ric_path.exists():
        ric = load_pickle(ric_path)
        print(f"\nRank IC count: {ric.count()}")
        print(f"Rank IC mean:  {ric.mean():.6f}")
        print(f"Rank IC std:   {ric.std():.6f}")
        print(f"Rank ICIR:     {ric.mean() / ric.std():.6f}")
        print("\nRank IC 前 10 行:")
        print(ric.head(10))
    else:
        print(f"未找到: {ric_path}")


def inspect_portfolio(report_path: Path, port_analysis_path: Path, indicator_analysis_path: Path):
    print_section("4. 组合回测 report / analysis")
    if report_path.exists():
        report = load_pickle(report_path)
        print(f"report shape: {getattr(report, 'shape', None)}")
        print(report.head(10))

        if isinstance(report, pd.DataFrame) and {"return", "bench", "cost"}.issubset(report.columns):
            total_return = (1 + report["return"]).prod() - 1
            total_bench = (1 + report["bench"]).prod() - 1
            total_cost = report["cost"].sum()
            excess_with_cost = report["return"] - report["bench"] - report["cost"]
            excess_without_cost = report["return"] - report["bench"]
            print("\n手工汇总:")
            print(f"策略累计收益:         {total_return:.6%}")
            print(f"基准累计收益:         {total_bench:.6%}")
            print(f"成本简单累计:         {total_cost:.6%}")
            print(f"日均超额收益(不扣成本): {excess_without_cost.mean():.6%}")
            print(f"日均超额收益(扣成本):   {excess_with_cost.mean():.6%}")
    else:
        print(f"未找到: {report_path}")

    if port_analysis_path.exists():
        analysis = load_pickle(port_analysis_path)
        print("\nport_analysis:")
        print(analysis)
    else:
        print(f"\n未找到: {port_analysis_path}")

    if indicator_analysis_path.exists():
        indicator_analysis = load_pickle(indicator_analysis_path)
        print("\nindicator_analysis:")
        print(indicator_analysis)
    else:
        print(f"\n未找到: {indicator_analysis_path}")


def main():
    if not MLRUNS_DIR.exists():
        print(f"未找到 mlruns 目录: {MLRUNS_DIR}")
        print("请先在 quant_platform 目录运行 qlib_demo/workflow_demo.py")
        sys.exit(1)

    experiment_dir = find_experiment_dir()
    run_dir = find_latest_run_dir(experiment_dir)

    print_section("0. 最新 workflow_demo run")
    print(f"mlruns:     {MLRUNS_DIR}")
    print(f"experiment: {experiment_dir.name}")
    print(f"run:        {run_dir.name}")
    print(f"artifacts:  {run_dir / 'artifacts'}")

    inspect_model(artifact_path(run_dir, "params.pkl"))
    inspect_signal(
        artifact_path(run_dir, "pred.pkl"),
        artifact_path(run_dir, "label.pkl"),
    )
    inspect_ic(
        artifact_path(run_dir, "sig_analysis", "ic.pkl"),
        artifact_path(run_dir, "sig_analysis", "ric.pkl"),
    )
    inspect_portfolio(
        artifact_path(run_dir, "portfolio_analysis", "report_normal_1day.pkl"),
        artifact_path(run_dir, "portfolio_analysis", "port_analysis_1day.pkl"),
        artifact_path(run_dir, "portfolio_analysis", "indicator_analysis_1day.pkl"),
    )


if __name__ == "__main__":
    main()
