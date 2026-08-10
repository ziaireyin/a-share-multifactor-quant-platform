"""
多因子合成 + 策略回测
========================
基于 IC 检验结果, 用有效因子合成多因子打分, 月度调仓选 Top N 等权持有,
计算策略净值、年化收益、夏普、最大回撤等指标.

策略设计:
- 因子: ROEAVG (质量) + PB (价值) + PETTM (价值, 作为对照)
       (剔除已验证失效的 MV 和 REV1M)
- 标准化: 截面 MAD 去极值 + Z-score
- 方向统一: 把"越小越买"的因子取负 (PB/PETTM), 让所有 z 越大越该买
- 合成: 等权平均
- 选股: 每月底 Score Top N, 等权持有 1 个月
- 基准: 同期全 300 只股池等权 (动态基准)
- 多空: Top N - Bottom N

用法:
    python backtest.py                  # 默认 Top 30, 用最新面板
    python backtest.py --top 50         # Top 50
    python backtest.py --factors ROEAVG,PB     # 只用某些因子
"""

import os
import glob
import argparse
import numpy as np
import pandas as pd

DATA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")

# 因子方向: +1 = 越大越买, -1 = 越小越买
FACTOR_DIRECTION = {
    'ROEAVG': +1,
    'PB':     -1,
    'PETTM':  -1,
    'MV':     -1,
    'REV1M':  -1,
}

# 默认使用的因子 (基于 IC 检验, 剔除失效的 MV 和 REV1M)
DEFAULT_FACTORS = ['ROEAVG', 'PB', 'PETTM']


def find_latest_panel():
    files = glob.glob(os.path.join(DATA_DIR, "panel_*.parquet"))
    if not files:
        raise FileNotFoundError("data 目录下没找到 panel_*.parquet")
    return max(files, key=os.path.getmtime)


def winsorize_zscore(s, k=5):
    """MAD 去极值 + Z-score 标准化"""
    s = pd.to_numeric(s, errors='coerce')
    med = s.median()
    mad = (s - med).abs().median()
    if mad and not pd.isna(mad):
        s = s.clip(med - k * mad, med + k * mad)
    std = s.std()
    if std and not pd.isna(std):
        return (s - s.mean()) / std
    return s * 0


def compute_score(group, factors):
    """单个调仓日的多因子合成 SCORE = 各因子 z-score (方向调整后) 的等权平均"""
    zs = pd.DataFrame(index=group.index)
    for f in factors:
        z = winsorize_zscore(group[f]) * FACTOR_DIRECTION[f]
        zs[f] = z
    return zs.mean(axis=1)  # 等权合成


def backtest(panel, factors, top_n=30):
    """月度调仓回测.
    返回 DataFrame, index=调仓日,
    列: PORT_RET (Top N 收益), BOT_RET (Bottom N 收益),
       BENCH_RET (全池等权), EXCESS, LONG_SHORT, N_TOP
    """
    dates = sorted(panel.index.get_level_values('DATE').unique())
    rows = []
    for date in dates:
        group = panel.xs(date, level='DATE').copy()
        if group['NEXT_M_RET'].notna().sum() == 0:
            continue
        group['SCORE'] = compute_score(group, factors)
        valid = group.dropna(subset=['SCORE', 'NEXT_M_RET'])
        if len(valid) < top_n * 2:
            continue
        top = valid.nlargest(top_n, 'SCORE')
        bot = valid.nsmallest(top_n, 'SCORE')
        rows.append({
            'DATE': date,
            'PORT_RET': top['NEXT_M_RET'].mean(),
            'BOT_RET': bot['NEXT_M_RET'].mean(),
            'BENCH_RET': valid['NEXT_M_RET'].mean(),
            'N_TOP': len(top),
        })
    df = pd.DataFrame(rows).set_index('DATE')
    df['EXCESS'] = df['PORT_RET'] - df['BENCH_RET']         # 相对全池超额
    df['LONG_SHORT'] = df['PORT_RET'] - df['BOT_RET']       # 多空收益
    return df


def perf_stats(rets, name):
    """月度收益率序列 → 年化指标"""
    rets = pd.to_numeric(rets, errors='coerce').dropna()
    if len(rets) == 0:
        return {'策略': name, 'N': 0}
    nav = (1 + rets).cumprod()
    total_ret = nav.iloc[-1] - 1
    n_months = len(rets)
    n_years = n_months / 12.0
    ann_ret = (1 + total_ret) ** (1 / n_years) - 1 if n_years > 0 else np.nan
    ann_vol = rets.std() * np.sqrt(12)
    sharpe = ann_ret / ann_vol if ann_vol and ann_vol > 0 else np.nan
    # 最大回撤
    dd = (nav / nav.cummax() - 1).min()
    # 月胜率
    win = (rets > 0).mean()
    return {
        '策略': name,
        'N月': n_months,
        '总收益': f"{total_ret * 100:+.2f}%",
        '年化收益': f"{ann_ret * 100:+.2f}%",
        '年化波动': f"{ann_vol * 100:.2f}%",
        '夏普': round(sharpe, 2) if not pd.isna(sharpe) else None,
        '最大回撤': f"{dd * 100:.2f}%",
        '月胜率': f"{win * 100:.1f}%",
    }


def try_plot(bt, top_n, out_path):
    """如果有 matplotlib, 画净值曲线"""
    try:
        import matplotlib
        matplotlib.use('Agg')  # 不弹窗
        import matplotlib.pyplot as plt
        plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'Arial']
        plt.rcParams['axes.unicode_minus'] = False

        fig, axes = plt.subplots(2, 1, figsize=(11, 8))

        # 上图: 净值曲线
        nav_port = (1 + bt['PORT_RET']).cumprod()
        nav_bot = (1 + bt['BOT_RET']).cumprod()
        nav_bench = (1 + bt['BENCH_RET']).cumprod()
        axes[0].plot(bt.index, nav_port, label=f'Top {top_n} 多头', linewidth=2)
        axes[0].plot(bt.index, nav_bench, label='基准 (全池等权)', linewidth=2, linestyle='--')
        axes[0].plot(bt.index, nav_bot, label=f'Bottom {top_n}', linewidth=1.5, alpha=0.7)
        axes[0].set_title(f'多因子选股策略 (Top {top_n}) — 净值曲线', fontsize=14)
        axes[0].set_ylabel('净值 (初始=1)')
        axes[0].legend()
        axes[0].grid(alpha=0.3)

        # 下图: 月度超额收益
        axes[1].bar(bt.index, bt['EXCESS'] * 100,
                    color=['g' if x > 0 else 'r' for x in bt['EXCESS']],
                    width=20, alpha=0.7)
        axes[1].axhline(0, color='black', linewidth=0.5)
        axes[1].set_title('月度超额收益 (Top N - 基准)')
        axes[1].set_ylabel('超额 (%)')
        axes[1].grid(alpha=0.3)

        plt.tight_layout()
        plt.savefig(out_path, dpi=120, bbox_inches='tight')
        print(f"[OK] 净值曲线图保存到: {out_path}")
        return True
    except Exception as e:
        print(f"[WARN] 画图失败 (跳过): {e}")
        return False


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--panel", default=None, help="panel parquet 路径")
    parser.add_argument("--top", type=int, default=30, help="选股数量, 默认 30")
    parser.add_argument("--factors", default=None,
                        help="使用的因子, 逗号分隔. 默认 ROEAVG,PB,PETTM")
    args = parser.parse_args()

    if args.panel is None:
        args.panel = find_latest_panel()
    if args.factors is None:
        factors = DEFAULT_FACTORS
    else:
        factors = [f.strip() for f in args.factors.split(",")]

    print(f"[INFO] 读取面板: {args.panel}")
    panel = pd.read_parquet(args.panel)
    print(f"[OK] 面板 shape={panel.shape}")
    print(f"[INFO] 使用因子: {factors}")
    print(f"[INFO] 因子方向: {[(f, '+' if FACTOR_DIRECTION[f]>0 else '-') for f in factors]}")
    print(f"[INFO] Top N = {args.top}")

    # 回测
    print(f"\n[STEP] 回测 Top {args.top}...")
    bt = backtest(panel, factors, top_n=args.top)
    print(f"[OK] 回测完成, {len(bt)} 个调仓周期")

    # 月度收益序列
    pd.set_option('display.precision', 4)
    pd.set_option('display.width', 120)
    print(f"\n=== 月度收益序列 (前 10 行) ===")
    print(bt.head(10).to_string())
    print(f"\n=== 月度收益序列 (后 10 行) ===")
    print(bt.tail(10).to_string())

    # 绩效汇总
    print(f"\n{'='*70}")
    print(f"=== 策略绩效汇总 (因子: {'+'.join(factors)}, Top {args.top}) ===")
    print(f"{'='*70}")
    stats = pd.DataFrame([
        perf_stats(bt['PORT_RET'], f'Top {args.top} 多头'),
        perf_stats(bt['BENCH_RET'], '基准 (全池等权)'),
        perf_stats(bt['BOT_RET'], f'Bottom {args.top} (对照组)'),
        perf_stats(bt['EXCESS'], f'Top {args.top} 超额 (相对基准)'),
        perf_stats(bt['LONG_SHORT'], f'多空组合 (Top - Bottom)'),
    ])
    print(stats.to_string(index=False))

    # 单因子对照: 看看不同因子组合的差异
    print(f"\n{'='*70}")
    print(f"=== 因子组合对照 (Top {args.top} 多头年化收益) ===")
    print(f"{'='*70}")
    factor_combos = [
        ['ROEAVG'],
        ['PB'],
        ['PETTM'],
        ['ROEAVG', 'PB'],
        ['ROEAVG', 'PB', 'PETTM'],
        ['ROEAVG', 'PB', 'PETTM', 'MV', 'REV1M'],
    ]
    rows = []
    for fc in factor_combos:
        bt_c = backtest(panel, fc, top_n=args.top)
        rows.append({**perf_stats(bt_c['PORT_RET'], '+'.join(fc)),
                     '超额年化': perf_stats(bt_c['EXCESS'], '_')['年化收益']})
    print(pd.DataFrame(rows).to_string(index=False))

    # 保存月度回测明细
    out_csv = os.path.join(DATA_DIR, f"backtest_top{args.top}.csv")
    bt.to_csv(out_csv)
    print(f"\n[OK] 月度回测明细保存到: {out_csv}")

    # 画图
    out_png = os.path.join(DATA_DIR, f"backtest_top{args.top}_nav.png")
    try_plot(bt, args.top, out_png)


if __name__ == "__main__":
    main()
