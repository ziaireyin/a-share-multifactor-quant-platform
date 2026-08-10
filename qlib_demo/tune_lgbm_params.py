"""
LightGBM 参数调优 - 基于158因子
调整: max_depth, num_leaves, num_boost_round
"""
import os
os.environ['NUMEXPR_MAX_THREADS'] = '1'
os.environ['OMP_NUM_THREADS'] = '1'

import time
import numpy as np
import pandas as pd
import qlib
from qlib.constant import REG_CN
from qlib.tests.config import CSI300_GBDT_TASK, CSI300_BENCH
from qlib.utils import init_instance_by_config
from qlib.workflow import R
from qlib.workflow.record_temp import SignalRecord, SigAnaRecord, PortAnaRecord
import mlflow

def run_with_params(exp_name, max_depth, num_leaves, num_boost_round, learning_rate=None):
    """运行单个参数组合"""
    print(f"\n{'='*60}")
    print(f"实验: {exp_name}")
    print(f"  max_depth = {max_depth}")
    print(f"  num_leaves = {num_leaves}")
    print(f"  num_boost_round = {num_boost_round}")
    if learning_rate:
        print(f"  learning_rate = {learning_rate}")
    print(f"{'='*60}")
    
    # 复制配置
    task = CSI300_GBDT_TASK.copy()
    
    # 修改模型参数
    task["model"]["kwargs"]["max_depth"] = max_depth
    task["model"]["kwargs"]["num_leaves"] = num_leaves
    task["model"]["kwargs"]["num_boost_round"] = num_boost_round
    task["model"]["kwargs"]["early_stopping_rounds"] = 50
    
    if learning_rate:
        task["model"]["kwargs"]["learning_rate"] = learning_rate
    
    # 固定随机种子
    task["model"]["kwargs"]["seed"] = 42
    
    # 数据集
    t0 = time.time()
    print(f"\n[1/3] 加载数据集...")
    dataset = init_instance_by_config(task["dataset"])
    print(f"  完成，用时 {time.time()-t0:.1f}s")
    
    # 训练
    t0 = time.time()
    print(f"\n[2/3] 训练LightGBM...")
    model = init_instance_by_config(task["model"])
    
    # 记录evals_result看训练过程
    evals_result = {}
    model.fit(dataset, verbose_eval=50, evals_result=evals_result)
    
    print(f"  完成，用时 {time.time()-t0:.1f}s")
    
    # 模型信息
    booster = model.model
    if hasattr(booster, "num_trees"):
        actual_trees = booster.num_trees()
        print(f"  实际训练树: {actual_trees}")
        if hasattr(booster, "best_iteration"):
            print(f"  best_iteration: {booster.best_iteration}")
    
    # 回测配置
    port_analysis_config = {
        "executor": {
            "class": "SimulatorExecutor",
            "module_path": "qlib.backtest.executor",
            "kwargs": {"time_per_step": "day", "generate_portfolio_metrics": True},
        },
        "strategy": {
            "class": "TopkDropoutStrategy",
            "module_path": "qlib.contrib.strategy.signal_strategy",
            "kwargs": {"signal": None, "topk": 50, "n_drop": 5},
        },
        "backtest": {
            "start_time": "2017-01-01",
            "end_time": "2020-08-01",
            "account": 100000000,
            "benchmark": CSI300_BENCH,
            "exchange_kwargs": {
                "freq": "day", "limit_threshold": 0.095, "deal_price": "close",
                "open_cost": 0.0005, "close_cost": 0.0015, "min_cost": 5,
            },
        },
    }
    
    port_analysis_config["strategy"]["kwargs"]["signal"] = (model, dataset)
    
    # MLflow记录
    try:
        mlflow.end_run()
    except:
        pass
    
    results = {}
    with R.start(experiment_name=exp_name):
        recorder = R.get_recorder()
        R.save_objects(**{"params.pkl": model})
        
        SignalRecord(model, dataset, recorder).generate()
        SigAnaRecord(recorder).generate()
        PortAnaRecord(recorder, port_analysis_config, "day").generate()
        
        print(f"\n[3/3] 实验完成! run_id: {recorder.id}")
        results['run_id'] = recorder.id
    
    return results

def main():
    print("="*70)
    print("LightGBM 参数调优")
    print("="*70)
    print("\n基准参数:")
    print("  max_depth = 8")
    print("  num_leaves = 210")
    print("  num_boost_round = 1000")
    print("  learning_rate = 0.0421")
    
    # 初始化Qlib
    print("\n初始化Qlib...")
    qlib.init(provider_uri="D:/量化/qlib_data/cn_data", region=REG_CN, mongo_db=False)
    
    # 参数组合测试
    param_configs = [
        # (name, max_depth, num_leaves, num_boost_round, learning_rate)
        ("tune_baseline", 8, 210, 1000, None),  # 基准
        ("tune_shallow", 6, 100, 1000, None),  # 更浅的树
        ("tune_deep", 12, 300, 1000, None),    # 更深的树
        ("tune_few_trees", 8, 210, 300, None),  # 更少的树
        ("tune_many_trees", 8, 210, 2000, None), # 更多的树
        ("tune_shallow_few", 6, 100, 300, None), # 浅树+少树（更简单）
        ("tune_low_lr", 8, 210, 2000, 0.02),   # 低学习率+多树
    ]
    
    results = []
    for name, depth, leaves, rounds, lr in param_configs:
        try:
            result = run_with_params(name, depth, leaves, rounds, lr)
            results.append({
                'name': name,
                'max_depth': depth,
                'num_leaves': leaves,
                'num_boost_round': rounds,
                'learning_rate': lr or 0.0421,
                'run_id': result.get('run_id', 'N/A'),
            })
        except Exception as e:
            print(f"\n❌ {name} 失败: {e}")
    
    # 汇总
    print("\n" + "="*70)
    print("参数调优完成！")
    print("="*70)
    print("\n实验汇总:")
    for r in results:
        print(f"  {r['name']}: depth={r['max_depth']}, leaves={r['num_leaves']}, rounds={r['num_boost_round']}, lr={r['learning_rate']}")
        print(f"    run_id: {r['run_id']}")
    
    print("\n请使用 inspect_workflow_result.py 查看各实验详细结果")

if __name__ == "__main__":
    main()
