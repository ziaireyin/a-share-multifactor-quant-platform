"""
查看两个实验的结果对比
"""
import pickle
from pathlib import Path

MLRUNS = Path("d:\\华润\\量化分析系统\\quant_platform\\mlruns")

def load_latest_run(exp_id):
    exp_dir = MLRUNS / exp_id
    if not exp_dir.exists():
        return None
    runs = [r for r in exp_dir.iterdir() if r.is_dir() and (r / "artifacts").exists()]
    if not runs:
        return None
    return max(runs, key=lambda x: x.stat().st_mtime)

def show_results(run_dir, name):
    print(f"\n{'='*70}")
    print(f"实验: {name}")
    print(f"Run: {run_dir.name}")
    print(f"{'='*70}")
    
    # IC
    ic_path = run_dir / "artifacts" / "sig_analysis" / "ic.pkl"
    if ic_path.exists():
        with open(ic_path, "rb") as f:
            ic = pickle.load(f)
            print(f"IC Mean: {ic.mean():.6f}")
            print(f"IC Std:  {ic.std():.6f}")
            print(f"ICIR:    {ic.mean()/ic.std():.6f}")
    
    # 回测报告
    report_path = run_dir / "artifacts" / "portfolio_analysis" / "report_normal_1day.pkl"
    if report_path.exists():
        with open(report_path, "rb") as f:
            report = pickle.load(f)
            total_return = (1 + report["return"]).cumprod().iloc[-1] - 1
            print(f"累计收益: {total_return*100:.2f}%")
    
    # 风险分析
    pa_path = run_dir / "artifacts" / "portfolio_analysis" / "port_analysis_1day.pkl"
    if pa_path.exists():
        with open(pa_path, "rb") as f:
            pa = pickle.load(f)
            if "excess_return_with_cost" in pa.index:
                er = pa.loc["excess_return_with_cost"]
                print(f"年化超额收益: {er.get('annualized_return', 0)*100:.2f}%")
                print(f"信息比率: {er.get('information_ratio', 0):.4f}")
                print(f"最大回撤: {er.get('max_drawdown', 0)*100:.2f}%")

# 基准实验
baseline_run = load_latest_run("417471308845293535")
if baseline_run:
    show_results(baseline_run, "基准 (158因子, feature_fraction=0.8879)")

# 新实验
new_run = load_latest_run("200080373737823102")
if new_run:
    show_results(new_run, "筛选近似 (158因子, feature_fraction=0.15)")
else:
    print("\n新实验未找到，检查所有实验目录:")
    for exp_dir in MLRUNS.iterdir():
        if exp_dir.is_dir() and (exp_dir / "meta.yaml").exists():
            meta = (exp_dir / "meta.yaml").read_text(encoding="utf-8")
            if "workflow_12factors" in meta or "12factors" in meta:
                print(f"  找到: {exp_dir.name}")
