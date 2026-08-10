"""
实验A - 保守型参数
对比实验B（基准）
"""
import os
os.environ['NUMEXPR_MAX_THREADS'] = '1'
os.environ['OMP_NUM_THREADS'] = '1'

import time
import numpy as np
import qlib
from qlib.constant import REG_CN
from qlib.tests.config import CSI300_GBDT_TASK, CSI300_BENCH
from qlib.utils import init_instance_by_config
from qlib.workflow import R
from qlib.workflow.record_temp import SignalRecord, SigAnaRecord, PortAnaRecord
import mlflow

def main():
    print("="*70)
    print("实验A - 保守型参数")
    print("="*70)
    print("\n参数设置:")
    print("  num_leaves = 100  (基准: 210)")
    print("  max_depth = 6     (基准: 8)")
    print("  num_boost_round = 500  (基准: 1000)")
    print("\n基准结果:")
    print("  年化超额收益: 12.72%")
    print("  信息比率: 1.45")
    print("  最大回撤: -6.62%")
    
    # 初始化Qlib
    print("\n" + "-"*70)
    print("[1/4] 初始化Qlib...")
    qlib.init(provider_uri="D:/量化/qlib_data/cn_data", region=REG_CN, mongo_db=False)
    
    # 配置
    task = CSI300_GBDT_TASK.copy()
    task["model"]["kwargs"]["num_leaves"] = 100
    task["model"]["kwargs"]["max_depth"] = 6
    task["model"]["kwargs"]["num_boost_round"] = 500
    task["model"]["kwargs"]["early_stopping_rounds"] = 50
    task["model"]["kwargs"]["seed"] = 42
    
    # 数据集
    t0 = time.time()
    print("\n[2/4] 加载数据集...")
    dataset = init_instance_by_config(task["dataset"])
    print(f"  完成，用时 {time.time()-t0:.1f}s")
    
    # 训练
    t0 = time.time()
    print("\n[3/4] 训练LightGBM...")
    model = init_instance_by_config(task["model"])
    model.fit(dataset, verbose_eval=50)
    print(f"  完成，用时 {time.time()-t0:.1f}s")
    
    # 模型信息
    booster = model.model
    if hasattr(booster, "num_trees"):
        print(f"  实际训练树: {booster.num_trees()}")
        if hasattr(booster, "best_iteration"):
            print(f"  best_iteration: {booster.best_iteration}")
    
    # 回测
    print("\n[4/4] 回测...")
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
    
    try:
        mlflow.end_run()
    except:
        pass
    
    with R.start(experiment_name="exp_A_conservative"):
        recorder = R.get_recorder()
        R.save_objects(**{"params.pkl": model})
        
        SignalRecord(model, dataset, recorder).generate()
        SigAnaRecord(recorder).generate()
        PortAnaRecord(recorder, port_analysis_config, "day").generate()
        
        print(f"\n✅ 实验完成! run_id: {recorder.id}")
    
    print("\n" + "="*70)
    print("实验A完成！请用 inspect_workflow_result.py 查看详细结果")
    print("="*70)

if __name__ == "__main__":
    main()
