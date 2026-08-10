"""
多因子选股 - 历史因子面板拉取
==================================
目标: 拉过去 N 年, 每个月末的截面因子 + 下月真实收益, 构造面板数据

输出: DataFrame (MultiIndex: DATE × CODE)
    列: PETTM, PB, ROEAVG, MV, REV1M, NEXT_M_RET

设计要点:
1. 动态股池: 每个调仓日单独取当时的市值前 N
2. 避免幸存者偏差: 当时是哪 300 只就用哪 300 只
3. 避免前视偏差: Choice 在 TradeDate=t 时只会返回 t 时点可获取的财报数据
4. 复权处理: csd 用 adjustflag=2 (前复权), 收益率不受除权影响

用法:
    python fetch_panel.py                     # 默认拉过去 12 个月, top 300
    python fetch_panel.py --years 3           # 过去 3 年
    python fetch_panel.py --start 2022-01-01 --end 2024-12-31
"""

import os
import sys
import time
import argparse
from datetime import datetime, timedelta

import numpy as np
import pandas as pd

# 复用 v2 脚本的工具函数
from fetch_factors_v2 import (
    login,
    get_all_a_share,
    call_css_chunked,
    call_csd_chunked,
)

OUT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")
os.makedirs(OUT_DIR, exist_ok=True)


def get_rebalance_dates(c, start, end):
    """取 [start, end] 之间每个月最后一个交易日.
    返回字符串列表, 格式 YYYY-MM-DD.
    """
    ret = c.tradedates(start, end, "period=1,order=1,market=CNSESH")
    dates = ret.Data if hasattr(ret, 'Data') else list(ret)
    if not dates:
        raise RuntimeError("tradedates 返回空")
    # 标准化为 datetime
    parsed = []
    for d in dates:
        s = str(d).replace("/", "-")
        if len(s) == 8 and s.isdigit():
            s = f"{s[:4]}-{s[4:6]}-{s[6:8]}"
        parsed.append(pd.to_datetime(s))
    df = pd.DataFrame({'date': parsed})
    df['ym'] = df['date'].dt.to_period('M')
    last_per_month = df.groupby('ym')['date'].max().sort_values()
    return [d.strftime('%Y-%m-%d') for d in last_per_month]


def fetch_one_rebalance_date(c, t_n, t_next, top_n=300):
    """单个调仓日的完整数据:
    - 股池: t_n 时点的市值前 top_n
    - 截面因子: PETTM, PB, ROEAVG, MV (at t_n)
    - REV1M: 过去 1 月复权收益 (反转因子)
    - NEXT_M_RET: t_n -> t_next 复权收益 (验证用的"答案")

    返回 DataFrame, index=CODE, 含 DATE 列(=t_n).
    """
    print(f"\n=== 调仓日 {t_n} (next: {t_next}) ===")

    # 1. 当时的全 A 股股池 (避免幸存者偏差)
    all_codes = get_all_a_share(c, t_n)

    # 2. 拉所有股票市值, 取 top_n
    print(f"  [step 1/4] 拉全 A 股市值并筛选 top {top_n}...")
    mv_df = call_css_chunked(c, all_codes, "MV", t_n)
    mv_df['MV'] = pd.to_numeric(mv_df['MV'], errors='coerce')
    mv_df = mv_df.dropna().sort_values('MV', ascending=False)
    pool = mv_df.head(top_n).index.tolist()
    print(f"      股池范围: {mv_df['MV'].iloc[top_n-1]/1e8:.1f}亿 ~ {mv_df['MV'].iloc[0]/1e8:.1f}亿")

    # 3. 拉截面因子: PETTM, PB, ROEAVG
    print(f"  [step 2/4] 拉截面因子 PETTM/PB/ROEAVG...")
    fac = call_css_chunked(c, pool, "PETTM,PB,ROEAVG", t_n)
    fac = fac.apply(pd.to_numeric, errors='coerce')
    fac['MV'] = mv_df.loc[pool, 'MV']

    # 4. 拉 close, 计算 REV1M (过去 1 月收益) 和 NEXT_M_RET (下月收益)
    print(f"  [step 3/4] 拉复权 CLOSE 算 REV1M / NEXT_M_RET...")
    rev_start = (datetime.strptime(t_n, '%Y-%m-%d') - timedelta(days=45)).strftime('%Y-%m-%d')
    if t_next is None:
        # 最后一个调仓日, 没有下月数据
        close_start, close_end = rev_start, t_n
    else:
        close_start, close_end = rev_start, t_next

    close_wide = call_csd_chunked(c, pool, "CLOSE",
                                  close_start, close_end,
                                  "adjustflag=2,period=1")

    t_n_dt = pd.to_datetime(t_n)
    # 4a. REV1M: 用 [t_n - 30天, t_n] 这段
    pre = close_wide.loc[:t_n_dt]
    if len(pre) >= 21:
        rev1m = pre.iloc[-1] / pre.iloc[-21] - 1
    elif len(pre) >= 2:
        rev1m = pre.iloc[-1] / pre.iloc[0] - 1
    else:
        rev1m = pd.Series(np.nan, index=pool)
    fac['REV1M'] = rev1m

    # 4b. NEXT_M_RET: 用 [t_n, t_next] 这段
    if t_next is not None:
        next_dt = pd.to_datetime(t_next)
        post = close_wide.loc[t_n_dt:next_dt]
        if len(post) >= 2:
            fac['NEXT_M_RET'] = post.iloc[-1] / post.iloc[0] - 1
        else:
            fac['NEXT_M_RET'] = np.nan
    else:
        fac['NEXT_M_RET'] = np.nan

    fac['DATE'] = t_n

    # 5. 打印一些统计供监控
    n_valid = fac[['PETTM', 'PB', 'ROEAVG', 'MV', 'REV1M']].dropna().shape[0]
    next_valid = fac['NEXT_M_RET'].notna().sum()
    print(f"  [step 4/4] 完成. 5因子齐全 {n_valid}/{len(fac)} 只; "
          f"NEXT_M_RET 齐全 {next_valid}/{len(fac)} 只")
    return fac


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--start", default=None, help="起始日 YYYY-MM-DD")
    parser.add_argument("--end", default=None, help="结束日 YYYY-MM-DD")
    parser.add_argument("--years", type=int, default=1,
                        help="如未指定 start/end, 拉过去N年 (默认1年)")
    parser.add_argument("--top", type=int, default=300, help="股池规模 (默认300)")
    parser.add_argument("--sleep", type=float, default=0.3,
                        help="每个调仓日之间 sleep 秒数, 防限流 (默认0.3)")
    args = parser.parse_args()

    if args.end is None:
        args.end = datetime.today().strftime("%Y-%m-%d")
    if args.start is None:
        start_dt = datetime.strptime(args.end, "%Y-%m-%d") - timedelta(days=365 * args.years + 30)
        args.start = start_dt.strftime("%Y-%m-%d")

    print(f"[INFO] 拉取区间: {args.start} ~ {args.end}, top {args.top}")

    c = login()
    try:
        # 1. 取所有月末交易日
        rebalance_dates = get_rebalance_dates(c, args.start, args.end)
        print(f"[INFO] 共 {len(rebalance_dates)} 个调仓日:")
        for i, d in enumerate(rebalance_dates):
            print(f"   T_{i:02d}  {d}")

        # 2. 逐个调仓日拉数据
        parts = []
        t_start = time.time()
        for i, t_n in enumerate(rebalance_dates):
            t_next = rebalance_dates[i + 1] if i + 1 < len(rebalance_dates) else None
            try:
                df = fetch_one_rebalance_date(c, t_n, t_next, args.top)
                parts.append(df)
            except Exception as e:
                print(f"  [ERR] {t_n} 失败: {e}, 跳过")
                continue
            elapsed = time.time() - t_start
            eta = elapsed / (i + 1) * (len(rebalance_dates) - i - 1)
            print(f"  [进度] {i+1}/{len(rebalance_dates)} 完成, "
                  f"已用 {elapsed:.0f}s, ETA {eta:.0f}s")
            time.sleep(args.sleep)

        # 3. 拼接面板
        print(f"\n[STEP] 拼接面板...")
        panel = pd.concat(parts, axis=0)
        panel.index.name = 'CODE'
        panel = panel.reset_index().set_index(['DATE', 'CODE']).sort_index()
        print(f"[OK] 面板 shape={panel.shape}")
        print(f"     列: {list(panel.columns)}")
        print(f"     时间跨度: {panel.index.get_level_values('DATE').min()} ~ "
              f"{panel.index.get_level_values('DATE').max()}")

        # 4. 保存
        start_tag = args.start.replace("-", "")
        end_tag = args.end.replace("-", "")
        pq_path = os.path.join(OUT_DIR, f"panel_top{args.top}_{start_tag}_{end_tag}.parquet")
        csv_path = os.path.join(OUT_DIR, f"panel_top{args.top}_{start_tag}_{end_tag}.csv")
        try:
            panel.to_parquet(pq_path)
            print(f"[OK] 保存 parquet: {pq_path}")
        except Exception as e:
            print(f"[WARN] parquet 保存失败: {e}")
        panel.to_csv(csv_path, encoding='utf-8-sig')
        print(f"[OK] 保存 csv: {csv_path}")

        # 5. 简单统计
        print(f"\n=== 各因子覆盖率 ===")
        for col in ['PETTM', 'PB', 'ROEAVG', 'MV', 'REV1M', 'NEXT_M_RET']:
            cov = panel[col].notna().sum() / len(panel) * 100
            print(f"  {col:12s}: {cov:.1f}%")

        print(f"\n=== 下月收益分布 (NEXT_M_RET, 已剔除最后一个调仓日) ===")
        print(panel['NEXT_M_RET'].dropna().describe().to_string())

    finally:
        try:
            from EmQuantAPI import c as _c
            _c.stop()
            print("\n[OK] Choice 已登出")
        except Exception:
            pass


if __name__ == "__main__":
    main()
