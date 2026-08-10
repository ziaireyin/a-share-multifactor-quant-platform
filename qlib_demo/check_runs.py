import pickle
from pathlib import Path

base = Path("d:/华润/量化分析系统/quant_platform/mlruns/417471308845293535")

print("="*60)
for run_dir in base.iterdir():
    if not run_dir.is_dir():
        continue
    pa_file = run_dir / "artifacts" / "portfolio_analysis" / "port_analysis_1day.pkl"
    if pa_file.exists():
        with open(pa_file, "rb") as f:
            pa = pickle.load(f)
        if "excess_return_with_cost" in pa.index:
            er = pa.loc["excess_return_with_cost"]
            print(f"\nRun: {run_dir.name[:16]}")
            print(f"  年化: {er.get('annualized_return',0)*100:.2f}%")
            print(f"  IR: {er.get('information_ratio',0):.2f}")
            print(f"  回撤: {er.get('max_drawdown',0)*100:.2f}%")

print("\n" + "="*60)
print("基准: 年化=12.72%, IR=1.45, 回撤=-6.62%")
