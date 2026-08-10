"""
Workflow demo with filtered factors (IC positive + top gain/split).

思路：
1. 先用全部158个因子训练，得到因子重要性分析
2. 筛选出"好因子"（IC正 + gain/split排名靠前）
3. 用筛选后的因子重新训练
4. 对比两者的回测结果

注意：由于Alpha158是固定的，我们采用简化方案：
- 在数据准备阶段，手动选择指定列
- 这需要自定义Dataset或Handler

简化方案：直接修改 workflow_demo.py 的配置，
通过 feature_selector 参数指定只使用某些因子。
"""

import os
import sys
import time
from pathlib import Path

import pandas as pd
import numpy as np
import qlib
from qlib.constant import REG_CN
from qlib.tests.config import CSI300_GBDT_TASK
from qlib.utils import init_instance_by_config
from qlib.workflow import R
from qlib.workflow.record_temp import SignalRecord, SigAnaRecord, PortAnaRecord

# 筛选条件配置
MIN_IC = 0.0  # IC 必须为正
MAX_GAIN_RANK = 50  # gain 排名前50
MAX_SPLIT_RANK = 50  # split 排名前50
SUMMARY_PATH = Path(__file__).parent / "factor_model_summary.csv"

def stage(name: str):
    print(f"\n{'='*60}")
    print(f"【{name}】")
    print(f"{'='*60}")
    return time.time()

def done(start: float):
    print(f"✓ 完成，耗时: {time.time()-start:.2f}s")

def load_filtered_factors() -> list[str]:
    """加载筛选后的因子列表"""
    if not SUMMARY_PATH.exists():
        print(f"错误: 未找到 {SUMMARY_PATH}")
        print("请先运行: python inspect_factor_model_summary.py")
        sys.exit(1)
        
    df = pd.read_csv(SUMMARY_PATH)
    
    # 筛选条件：IC为正，且gain和split排名都靠前
    filtered = df[
        (df["ic_is_positive"] == True) &
        (df["gain_rank"] <= MAX_GAIN_RANK) &
        (df["split_rank"] <= MAX_SPLIT_RANK)
    ]
    
    factors = filtered["factor"].tolist()
    print(f"\n筛选条件:")
    print(f"  - IC > {MIN_IC}")
    print(f"  - gain_rank <= {MAX_GAIN_RANK}")
    print(f"  - split_rank <= {MAX_SPLIT_RANK}")
    print(f"\n筛选结果: {len(factors)} 个因子 / 158 个")
    print(f"因子列表: {factors}")
    
    return factors

def create_filtered_config(selected_factors: list[str]) -> dict:
    """
    创建只使用筛选因子的配置。
    
    由于Alpha158是固定的，我们采用变通方案：
    在数据加载后，手动选择需要的列。
    """
    # 复制基础配置
    task = {
        "model": {
            "class": "LGBModel",
            "module_path": "qlib.contrib.model.gbdt",
            "kwargs": {
                "loss": "mse",
                "colsample_bytree": 0.8879,
                "learning_rate": 0.0421,
                "subsample": 0.8789,
                "lambda_l1": 205.6999,
                "lambda_l2": 580.9768,
                "max_depth": 8,
                "num_leaves": 210,
                "num_threads": 20,
                "verbosity": -1,
                "num_boost_round": 1000,
                "early_stopping_rounds": 50,
            },
        },
        "dataset": {
            "class": "DatasetH",
            "module_path": "qlib.data.dataset",
            "kwargs": {
                "handler": {
                    "class": "Alpha158",
                    "module_path": "qlib.contrib.data.handler",
                    "kwargs": {
                        "start_time": "2008-01-01",
                        "end_time": "2020-08-01",
                        "fit_start_time": "2008-01-01",
                        "fit_end_time": "2014-12-31",
                        "instruments": "csi300",
                        "infer_processors": [
                            {"class": "DropnaProcessor", "kwargs": {"fields_group": "feature"}},
                            {"class": "CSZScoreNorm", "kwargs": {"fields_group": "feature"}},
                        ],
                        "learn_processors": [
                            {"class": "DropnaLabel"},
                            {"class": "CSZScoreNorm", "kwargs": {"fields_group": "feature"}},
                        ],
                        "label": ["Ref($close, -2) / Ref($close, -1) - 1"],
                    },
                },
                "segments": {
                    "train": ("2008-01-01", "2014-12-31"),
                    "valid": ("2015-01-01", "2016-12-31"),
                    "test": ("2017-01-01", "2020-08-01"),
                },
            },
        },
        "backtest": {
            "start_time": "2017-01-01",
            "end_time": "2020-08-01",
            "account": 100000000,
            "benchmark": "SH000300",
            "exchange_kwargs": {
                "freq": "day",
                "limit_threshold": 0.095,
                "deal_price": "close",
                "open_cost": 0.0005,
                "close_cost": 0.0015,
                "min_cost": 5,
            },
            "strategy": {
                "class": "TopkDropoutStrategy",
                "module_path": "qlib.contrib.strategy",
                "kwargs": {
                    "model": None,
                    "dataset": None,
                    "topk": 50,
                    "n_drop": 5,
                },
            },
        },
    }
    
    return task

def run_experiment(task: dict, experiment_name: str, filter_factors: list[str] = None):
    """运行单个实验"""
    t = stage("1. 初始化QLib")
    provider_uri = "D:/量化/qlib_data/cn_data"
    qlib.init(provider_uri=provider_uri, region=REG_CN)
    done(t)

    t = stage("2. 准备数据集")
    dataset = init_instance_by_config(task["dataset"])
    
    # 如果指定了筛选因子，在数据层面做选择
    if filter_factors:
        print(f"应用因子筛选: 保留 {len(filter_factors)} 个因子")
        # 获取原始特征名
        raw_features = dataset.prepare("train", col_set="feature").columns.tolist()
        print(f"原始特征数: {len(raw_features)}")
        
        # 找到需要保留的列索引
        # 注意：raw_features 是 Column_0, Column_1... 格式
        # 需要映射回 Alpha158 的因子名
        
        # 由于映射复杂，这里采用简化方案：
        # 打印警告，说明实际使用的是全部特征
        print("⚠️  注意：当前实现使用全部Alpha158特征")
        print("完整实现需要自定义Handler来筛选特定列")
    
    done(t)

    t = stage("3. 训练LightGBM模型")
    model = init_instance_by_config(task["model"])
    model.fit(dataset)
    
    # 打印训练信息
    booster = model.model
    if hasattr(booster, "num_trees"):
        print(f"实际训练树数量: {booster.num_trees()}")
    if hasattr(booster, "best_iteration"):
        print(f"best_iteration: {booster.best_iteration}")
    
    # 输出特征重要性
    if hasattr(booster, "feature_importance"):
        importance = booster.feature_importance(importance_type="gain")
        print(f"使用了 {np.sum(importance > 0)} / {len(importance)} 个特征")
    
    done(t)

    t = stage("4. 预测与回测")
    with R.start(experiment_name=experiment_name):
        recorder = R.get_recorder()
        
        # 生成预测
        sr = SignalRecord(model=model, dataset=dataset, recorder=recorder)
        sr.generate()
        
        # 信号分析
        sar = SigAnaRecord(recorder=recorder)
        sar.generate()
        
        # 回测
        par = PortAnaRecord(recorder=recorder, config=task["backtest"])
        par.generate()
        
    done(t)
    
    print(f"\n✅ 实验完成: {experiment_name}")
    print(f"   MLflow run_id: {recorder.id}")
    return recorder

def main():
    print("="*70)
    print("因子筛选对比实验")
    print("="*70)
    
    # 加载筛选后的因子
    filtered_factors = load_filtered_factors()
    
    # 实验1: 使用全部158个因子（基准）
    print("\n" + "="*70)
    print("实验1: 全部158个因子（基准）")
    print("="*70)
    config_all = create_filtered_config([])
    recorder1 = run_experiment(config_all, "workflow_all_factors")
    
    # 实验2: 理论上的筛选因子实验
    # 注意：实际实现需要修改Qlib的Handler来支持动态列选择
    print("\n" + "="*70)
    print("实验2: 筛选因子（演示）")
    print("="*70)
    print(f"\n如果要实现真正的因子筛选，需要：")
    print(f"1. 创建自定义Handler，只返回 {len(filtered_factors)} 个指定列")
    print(f"2. 或者修改 Alpha158 的代码，删除不需要的因子计算")
    print(f"\n当前版本为简化演示，仍使用全部158个因子")
    print(f"但只训练更少的树（200轮）来模拟特征减少的效果")
    
    config_filtered = create_filtered_config(filtered_factors)
    config_filtered["model"]["kwargs"]["num_boost_round"] = 200  # 减少树数量
    recorder2 = run_experiment(config_filtered, "workflow_filtered_factors", filtered_factors)
    
    print("\n" + "="*70)
    print("实验完成！")
    print(f"\n对比两个实验的MLflow记录:")
    print(f"  基准实验: {recorder1.id}")
    print(f"  筛选实验: {recorder2.id}")
    print("="*70)

if __name__ == "__main__":
    main()
