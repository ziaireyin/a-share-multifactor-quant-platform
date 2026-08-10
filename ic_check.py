"""
单因子 IC 检验
========================
读取 panel.parquet, 对每个因子计算:
  - Pearson IC (普通相关系数)
  - Spearman/Rank IC (秩相关, 更稳健, 不受极端值影响)
  - IC_mean / IC_std / IC_IR / 胜率 / t 值

用法:
    python ic_check.py                           # 默认读最新的 panel
    python ic_check.py --panel data/panel_top50_xxx.parquet
"""

import os
import glob
import argparse
import numpy as np
import pandas as pd
from scipy import stats

DATA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")

# 因子的"期望方向": +1 表示越大越该买, -1 表示越小越该买
# (注意这里是"原始字段"的方向, 不是 zscore 后的)
FACTOR_DIRECTION = {
    'PETTM':  -1,   # PE 越低越好
    'PB':     -1,   # PB 越低越好
    'ROEAVG': +1,   # ROE 越高越好
    'MV':     -1,   # 小市值效应, 越小越好
    'REV1M':  -1,   # 反转: 过去 1 月收益越低, 下月越涨
}


def find_latest_panel():
    files = glob.glob(os.path.join(DATA_DIR, "panel_*.parquet"))
    if not files:
        raise FileNotFoundError("data 目录下没找到 panel_*.parquet")
    latest = max(files, key=os.path.getmtime)
    return latest


def winsorize_series(s, k=5):
    """中位数 MAD 去极值, 防止极端值扭曲相关系数"""
    s = pd.to_numeric(s, errors='coerce')
    med = s.median()
    mad = (s - med).abs().median()
    if mad and not pd.isna(mad):
        s = s.clip(med - k * mad, med + k * mad)
    return s


def compute_ic_per_date(group, factor_col, ret_col='NEXT_M_RET'):
    """单个调仓日的 IC: 返回 (pearson_ic, spearman_ic, n_valid)"""
    x = winsorize_series(group[factor_col])
    y = pd.to_numeric(group[ret_col], errors='coerce')
    mask = x.notna() & y.notna()
    if mask.sum() < 5:
        return np.nan, np.nan, mask.sum()
    x, y = x[mask], y[mask]
    pearson_ic = x.corr(y)                      # 普通 IC
    spearman_ic = x.rank().corr(y.rank())       # Rank IC (秩相关)
    return pearson_ic, spearman_ic, mask.sum()


def compute_ic_table(panel, factors):
    """对每个因子, 在每个调仓日算 IC, 返回:
       pearson_df, spearman_df  (index=DATE, columns=factor)
    """
    pearson_rows = []
    spearman_rows = []
    n_rows = []
    dates = panel.index.get_level_values('DATE').unique()
    for date in dates:
        group = panel.xs(date, level='DATE')
        # 跳过 NEXT_M_RET 全空的调仓日(最后一个)
        if group['NEXT_M_RET'].notna().sum() == 0:
            continue
        p_row = {'DATE': date}
        s_row = {'DATE': date}
        n_row = {'DATE': date}
        for f in factors:
            p, s, n = compute_ic_per_date(group, f)
            p_row[f] = p
            s_row[f] = s
            n_row[f] = n
        pearson_rows.append(p_row)
        spearman_rows.append(s_row)
        n_rows.append(n_row)
    pearson_df = pd.DataFrame(pearson_rows).set_index('DATE')
    spearman_df = pd.DataFrame(spearman_rows).set_index('DATE')
    n_df = pd.DataFrame(n_rows).set_index('DATE')
    return pearson_df, spearman_df, n_df


def summarize_ic(ic_df, factors, direction):
    """对每个因子算汇总统计"""
    rows = []
    for f in factors:
        ic = ic_df[f].dropna()
        if len(ic) == 0:
            continue
        ic_mean = ic.mean()
        ic_std = ic.std(ddof=1) if len(ic) > 1 else np.nan
        ic_ir = ic_mean / ic_std if ic_std and not pd.isna(ic_std) else np.nan
        # t 值: 检验 IC 均值是否显著不为 0
        if len(ic) > 1:
            t_stat = ic_mean / (ic_std / np.sqrt(len(ic)))
        else:
            t_stat = np.nan
        # 胜率: IC 符号与期望方向一致的月份比例
        expected_sign = direction[f]
        win_rate = (np.sign(ic) == expected_sign).mean()
        rows.append({
            '因子': f,
            '期望方向': '+' if expected_sign > 0 else '-',
            'N': len(ic),
            'IC_mean': round(ic_mean, 4),
            'IC_std': round(ic_std, 4) if not pd.isna(ic_std) else None,
            'IC_IR': round(ic_ir, 3) if not pd.isna(ic_ir) else None,
            't值': round(t_stat, 2) if not pd.isna(t_stat) else None,
            '胜率': f"{win_rate*100:.1f}%",
            '|IC|>0.02 比例': f"{(ic.abs() > 0.02).mean()*100:.1f}%",
        })
    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--panel", default=None, help="panel parquet 路径")
    args = parser.parse_args()

    if args.panel is None:
        args.panel = find_latest_panel()
    print(f"[INFO] 读取面板: {args.panel}")

    panel = pd.read_parquet(args.panel)
    print(f"[OK] 面板 shape={panel.shape}")
    print(f"     时间跨度: {panel.index.get_level_values('DATE').min()} ~ "
          f"{panel.index.get_level_values('DATE').max()}")
    n_dates = panel.index.get_level_values('DATE').nunique()
    print(f"     调仓日数: {n_dates}")

    factors = list(FACTOR_DIRECTION.keys())

    # 计算 IC
    print(f"\n[STEP] 计算每个调仓日的 IC...")
    pearson_df, spearman_df, n_df = compute_ic_table(panel, factors)
    print(f"[OK] 有效调仓日数(NEXT_M_RET 非空): {len(pearson_df)}")

    if len(pearson_df) < 5:
        print(f"\n[警告] 有效调仓日数过少({len(pearson_df)}), "
              f"统计意义不显著, 结果仅用于流程验证!")

    # 详细 IC 序列
    pd.set_option('display.precision', 4)
    pd.set_option('display.width', 120)
    print(f"\n=== Pearson IC 序列 ===")
    print(pearson_df.to_string())
    print(f"\n=== Spearman (Rank) IC 序列 ===")
    print(spearman_df.to_string())
    print(f"\n=== 每个调仓日有效样本数 ===")
    print(n_df.to_string())

    # 汇总
    print(f"\n{'='*70}")
    print(f"=== Pearson IC 汇总 (因子原始值 vs 下月收益) ===")
    print(f"{'='*70}")
    summary_p = summarize_ic(pearson_df, factors, FACTOR_DIRECTION)
    print(summary_p.to_string(index=False))

    print(f"\n{'='*70}")
    print(f"=== Spearman (Rank) IC 汇总 ★ 行业标准指标 ★ ===")
    print(f"{'='*70}")
    summary_s = summarize_ic(spearman_df, factors, FACTOR_DIRECTION)
    print(summary_s.to_string(index=False))

    # 解读
    print(f"\n=== 简单解读 ===")
    for _, row in summary_s.iterrows():
        f = row['因子']
        ic = row['IC_mean']
        expected = FACTOR_DIRECTION[f]
        if (ic > 0) == (expected > 0):
            verdict = "方向符合预期 ✓"
        else:
            verdict = "方向反了 ✗"
        if abs(ic) < 0.02:
            strength = "信号很弱"
        elif abs(ic) < 0.05:
            strength = "信号一般"
        elif abs(ic) < 0.10:
            strength = "信号不错"
        else:
            strength = "信号很强(注意是否过拟合)"
        print(f"  {f:8s}: Rank IC = {ic:+.4f}, {verdict}, {strength}")


if __name__ == "__main__":
    main()
