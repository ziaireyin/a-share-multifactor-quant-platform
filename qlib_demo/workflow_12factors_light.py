"""
轻量级12因子实验 - 减少内存使用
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

def main():
    print("="*70)
    print("12因子轻量级实验")
    print("="*70)
    
    # 初始化
    print("\n[1/5] 初始化...")
    qlib.init(provider_uri="D:/量化/qlib_data/cn_data", region=REG_CN, mongo_db=False)
    
    # 修改模型参数
    print("\n[2/5] 配置模型...")
    task = CSI300_GBDT_TASK.copy()
    
    # 关键修改：减少特征使用比例
    task["model"]["kwargs"]["feature_fraction"] = 0.15
    print(f"  feature_fraction = 0.15 (标准版是 0.8879)")
    print("  这意味着每次迭代只用15%的特征")
    
    # 数据集
    print("\n[3/5] 加载数据集...")
    dataset = init_instance_by_config(task["dataset"])
    print(f"  数据集加载完成")
    
    # 训练
    print("\n[4/5] 训练LightGBM...")
    model = init_instance_by_config(task["model"])
    model.fit(dataset, verbose_eval=50)
    
    # 查看特征使用情况
    booster = model.model
    if hasattr(booster, "feature_importance"):
        gain_imp = booster.feature_importance(importance_type="gain")
        used = np.sum(gain_imp > 0)
        total = len(gain_imp)
        print(f"  实际使用特征: {used} / {total} ({used/total*100:.1f}%)")
        if hasattr(booster, "num_trees"):
            print(f"  训练树数量: {booster.num_trees()}")
    
    # 回测
    print("\n[5/5] 回测...")
    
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
            "kwargs": {"signal": (model, dataset), "topk": 50, "n_drop": 5},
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
    
    import mlflow
    try:
        mlflow.end_run()
    except:
        pass
    
    with R.start(experiment_name="workflow_12factors_light"):
        recorder = R.get_recorder()
        R.save_objects(**{"params.pkl": model})
        
        SignalRecord(model, dataset, recorder).generate()
        SigAnaRecord(recorder).generate()
        PortAnaRecord(recorder, port_analysis_config, "day").generate()
        
        print(f"\n✅ 实验完成! run_id: {recorder.id}")
    
    print("\n" + "="*70)
    print("实验名称: workflow_12factors_light")
    print("对比基准: workflow_demo (feature_fraction=0.8879)")
    print("="*70)

if __name__ == "__main__":
    main()
