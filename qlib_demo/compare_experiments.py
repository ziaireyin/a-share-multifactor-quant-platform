"""
对比两个实验结果：
1. 基准实验（158因子，feature_fraction=0.8879）
2. 筛选实验（158因子，feature_fraction=0.15）
"""

import pandas as pd
from pathlib import Path
import pickle

MLRUNS_DIR = Path(__file__).parent.parent / "mlruns"

def find_experiment(name: str):
    """查找实验目录"""
    for exp_dir in MLRUNS_DIR.iterdir():
        if exp_dir.is_dir() and (exp_dir / "meta.yaml").exists():
            meta = (exp_dir / "meta.yaml").read_text(encoding="utf-8")
            if f"name: {name}" in meta:
                return exp_dir
    return None

def get_latest_run(exp_dir: Path):
    """获取最新的run"""
    runs = [r for r in exp_dir.iterdir() if r.is_dir() and (r / "artifacts").exists()]
    if not runs:
        return None
    return max(runs, key=lambda x: x.stat().st_mtime)

def load_metrics(run_dir: Path):
    """加载指标"""
    metrics = {}
    
    # 加载IC指标
    ic_path = run_dir / "artifacts" / "sig_analysis" / "ic.pkl"
    if ic_path.exists():
        with open(ic_path, "rb") as f:
            ic = pickle.load(f)
            metrics["IC_mean"] = ic.mean()
            metrics["IC_std"] = ic.std()
            metrics["ICIR"] = ic.mean() / ic.std()
    
    # 加载回测报告
    report_path = run_dir / "artifacts" / "portfolio_analysis" / "report_normal_1day.pkl"
    if report_path.exists():
        with open(report_path, "rb") as f:
            report = pickle.load(f)
            if "return" in report.columns:
                metrics["cumulative_return"] = (1 + report["return"]).cumprod().iloc[-1] - 1
    
    # 加载风险分析
    port_analysis_path = run_dir / "artifacts" / "portfolio_analysis" / "port_analysis_1day.pkl"
    if port_analysis_path.exists():
        with open(port_analysis_path, "rb") as f:
            pa = pickle.load(f)
            if "excess_return_with_cost" in pa.index:
                er = pa.loc["excess_return_with_cost"]
                metrics["annualized_return"] = er.get("annualized_return", None)
                metrics["information_ratio"] = er.get("information_ratio", None)
                metrics["max_drawdown"] = er.get("max_drawdown", None)
    
    return metrics

def main():
    print("="*70)
    print("实验对比：基准 vs 筛选因子近似")
    print("="*70)
    
    # 查找实验
    exp_baseline = find_experiment("workflow_demo")
    exp_filtered = find_experiment("workflow_12factors_approx")
    
    if not exp_baseline:
        print("错误: 未找到基准实验 'workflow_demo'")
        return
    
    if not exp_filtered:
        print("错误: 未找到筛选实验 'workflow_12factors_approx'")
        return
    
    print(f"\n基准实验目录: {exp_baseline.name}")
    print(f"筛选实验目录: {exp_filtered.name}")
    
    # 获取最新run
    run_baseline = get_latest_run(exp_baseline)
    run_filtered = get_latest_run(exp_filtered)
    
    print(f"\n基准实验run: {run_baseline.name if run_baseline else 'None'}")
    print(f"筛选实验run: {run_filtered.name if run_filtered else 'None'}")
    
    # 加载指标
    if run_baseline:
        metrics_baseline = load_metrics(run_baseline)
        print("\n" + "="*70)
        print("【基准实验】158因子，标准参数")
        print("="*70)
        for k, v in metrics_baseline.items():
            if v is not None:
                if isinstance(v, float):
                    print(f"  {k}: {v:.6f}")
                else:
                    print(f"  {k}: {v}")
    
    if run_filtered:
        metrics_filtered = load_metrics(run_filtered)
        print("\n" + "="*70)
        print("【筛选实验】158因子，feature_fraction=0.15")
        print("="*70)
        for k, v in metrics_filtered.items():
            if v is not None:
                if isinstance(v, float):
                    print(f"  {k}: {v:.6f}")
                else:
                    print(f"  {k}: {v}")
    
    # 对比
    if run_baseline and run_filtered:
        print("\n" + "="*70)
        print("对比总结")
        print("="*70)
        
        keys = ["IC_mean", "ICIR", "annualized_return", "information_ratio"]
        for key in keys:
            v1 = metrics_baseline.get(key)
            v2 = metrics_filtered.get(key)
            if v1 is not None and v2 is not None:
                delta = v2 - v1
                pct = (delta / v1 * 100) if v1 != 0 else float('inf')
                print(f"\n{key}:")
                print(f"  基准: {v1:.6f}")
                print(f"  筛选: {v2:.6f}")
                print(f"  变化: {delta:+.6f} ({pct:+.2f}%)")

if __name__ == "__main__":
    main()
