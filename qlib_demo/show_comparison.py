"""
对比实验结果
"""
import pickle
from pathlib import Path

base = Path("d:/华润/量化分析系统/quant_platform/mlruns/417471308845293535")

print("="*70)
print("已有实验结果对比")
print("="*70)

for run_dir in sorted(base.iterdir()):
    if not run_dir.is_dir():
        continue
    
    pa_file = run_dir / "artifacts" / "portfolio_analysis" / "port_analysis_1day.pkl"
    if not pa_file.exists():
        continue
    
    try:
        with open(pa_file, "rb") as f:
            pa = pickle.load(f)
        
        if "excess_return_with_cost" in pa.index:
            er = pa.loc["excess_return_with_cost"]
            ann_ret = er.get('annualized_return', 0)
            ir = er.get('information_ratio', 0)
            mdd = er.get('max_drawdown', 0)
            
            print(f"\nRun: {run_dir.name[:16]}...")
            print(f"  年化超额收益: {ann_ret*100:.2f}%")
            print(f"  信息比率:     {ir:.4f}")
            print(f"  最大回撤:     {mdd*100:.2f}%")
    except Exception as e:
        pass

print("\n" + "="*70)
print("参考基准 (workflow_demo):")
print("  年化超额收益: 12.72%")
print("  信息比率:     1.45")
print("  最大回撤:     -6.62%")
print("="*70)
