"""
完整实现：只用12个筛选后的因子训练LightGBM并回测

对比实验：
- 实验1: 158个因子（基准）
- 实验2: 12个筛选因子（IC正 + gain/split前50）
"""

import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import qlib
from qlib.constant import REG_CN
from qlib.tests.config import CSI300_GBDT_TASK
from qlib.utils import init_instance_by_config
from qlib.workflow import R
from qlib.workflow.record_temp import SignalRecord, SigAnaRecord, PortAnaRecord

# 添加当前目录到路径，以便导入自定义Handler
sys.path.insert(0, str(Path(__file__).parent))

# 12个筛选后的因子（来自之前的分析）
SELECTED_12_FACTORS = [
    "RESI5",    # 5日趋势残差，split排名第1
    "STD20",    # 20日波动率，split排名第2
    "STD30",    # 30日波动率，split排名第4
    "STD10",    # 10日波动率，split排名第7
    "STD60",    # 60日波动率，split排名第10
    "STD5",     # 5日波动率，split排名第5
    "BETA60",   # 60日Beta，split排名第30
    "KLEN",     # K线长度，split排名第25
    "HIGH0",    # 最高价位置
    "RSV30",    # 30日RSV
    "RSQR60",   # 60日RSQ，split排名第15
    "ROC5",     # 5日收益率
]

def stage(name: str):
    print(f"\n{'='*60}")
    print(f"【{name}】")
    print(f"{'='*60}")
    return time.time()

def done(start: float):
    print(f"✓ 完成，耗时: {time.time()-start:.2f}s")

def run_experiment(experiment_name: str, use_12_factors: bool = False):
    """
    运行单个实验
    
    Args:
        experiment_name: MLflow实验名
        use_12_factors: 是否使用12因子（False则用Alpha158全部158个）
    """
    t = stage(f"初始化QLib - {experiment_name}")
    provider_uri = "D:/量化/qlib_data/cn_data"
    qlib.init(provider_uri=provider_uri, region=REG_CN)
    done(t)

    t = stage("准备数据集")
    
    if use_12_factors:
        # 使用12因子配置
        from custom_12factor_handler import create_12factor_task
        task = create_12factor_task()
        print(f"✓ 使用12因子: {SELECTED_12_FACTORS}")
    else:
        # 使用标准158因子配置
        task = CSI300_GBDT_TASK
        print(f"✓ 使用标准Alpha158（158个因子）")
    
    dataset = init_instance_by_config(task["dataset"])
    
    # 验证特征数量
    sample_features = dataset.prepare("train", col_set="feature")
    print(f"✓ 实际特征数: {len(sample_features.columns)}")
    print(f"✓ 特征列名: {list(sample_features.columns)}")
    done(t)

    t = stage("训练LightGBM")
    model = init_instance_by_config(task["model"])
    model.fit(dataset)
    
    # 打印训练信息
    booster = model.model
    if hasattr(booster, "num_trees"):
        print(f"实际训练树数量: {booster.num_trees()}")
    if hasattr(booster, "best_iteration"):
        print(f"best_iteration: {booster.best_iteration}")
    
    # 特征重要性
    if hasattr(booster, "feature_importance"):
        gain_imp = booster.feature_importance(importance_type="gain")
        split_imp = booster.feature_importance(importance_type="split")
        used = np.sum((gain_imp > 0) | (split_imp > 0))
        print(f"使用了 {used} / {len(gain_imp)} 个特征")
        
        # 打印各特征重要性
        feature_names = list(sample_features.columns)
        importance_df = pd.DataFrame({
            'feature': feature_names,
            'gain': gain_imp,
            'split': split_imp,
        }).sort_values('gain', ascending=False)
        print("\n特征重要性排名:")
        print(importance_df.to_string(index=False))
    
    done(t)

    t = stage("预测与回测")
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
    print("12因子 vs 158因子 对比实验")
    print("="*70)
    print("\n选中的12个因子:")
    for i, f in enumerate(SELECTED_12_FACTORS, 1):
        print(f"  {i:2d}. {f}")
    
    # 实验1: 158因子基准
    print("\n" + "="*70)
    print("实验1: 158因子（基准）")
    print("="*70)
    recorder_158 = run_experiment("workflow_158_factors", use_12_factors=False)
    
    # 实验2: 12因子
    print("\n" + "="*70)
    print("实验2: 12因子（IC正 + gain/split前50）")
    print("="*70)
    recorder_12 = run_experiment("workflow_12_factors", use_12_factors=True)
    
    # 对比总结
    print("\n" + "="*70)
    print("实验完成！对比结果:")
    print("="*70)
    print(f"\n158因子实验: {recorder_158.id}")
    print(f"12因子实验:  {recorder_12.id}")
    print("\n请在MLflow中对比两个实验的:")
    print("  - IC/Rank IC")
    print("  - 回测收益")
    print("  - 风险指标")
    print("="*70)

if __name__ == "__main__":
    main()
