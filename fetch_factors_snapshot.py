"""
多因子选股 - 因子快照拉取脚本
=====================================
拉取沪深300成分股在某个交易日的5个经典因子值，存为CSV和Parquet。

5个因子:
    1. EP      = 1/PETTM    (价值因子)
    2. BP      = 1/PBLF     (价值因子)
    3. ROETTM                (质量因子)
    4. LN_LIQMV              (规模因子,负向)
    5. REV_1M                (1月反转因子,负向)

用法:
    python fetch_factors_snapshot.py                 # 默认最近交易日
    python fetch_factors_snapshot.py --date 2024-01-31
"""

import os
import sys
import argparse
from datetime import datetime, timedelta

import numpy as np
import pandas as pd

# ----------- Choice 登录配置 -----------
CHOICE_USERNAME = os.environ.get("CHOICE_USERNAME")
CHOICE_PASSWORD = os.environ.get("CHOICE_PASSWORD")

# 输出目录
OUT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")
os.makedirs(OUT_DIR, exist_ok=True)


def login():
    """登录 Choice"""
    if not CHOICE_USERNAME or not CHOICE_PASSWORD:
        raise RuntimeError("请先设置环境变量 CHOICE_USERNAME 和 CHOICE_PASSWORD")
    from EmQuantAPI import c
    options = f"ForceLogin=1,UserName={CHOICE_USERNAME},Password={CHOICE_PASSWORD}"
    ret = c.start(options)
    if ret.ErrorCode != 0:
        raise RuntimeError(f"Choice 登录失败: {ret.ErrorCode} {ret.ErrorMsg}")
    print(f"[OK] Choice 登录成功")
    return c


def resolve_trade_date(c, date_str=None):
    """解析交易日: 如果给的不是交易日,自动取最近的前一个交易日
    思路: 用 tradedates 取 [date-15, date] 区间的所有交易日, 取最后一个.
    """
    if date_str is None:
        date_str = datetime.today().strftime("%Y-%m-%d")
    start = (datetime.strptime(date_str, "%Y-%m-%d") - timedelta(days=15)).strftime("%Y-%m-%d")
    ret = c.tradedates(start, date_str, "period=1,order=1,market=CNSESH")
    # ret 可能是 EmQuantData 或 DataFrame (取决于参数)
    if hasattr(ret, 'ErrorCode') and ret.ErrorCode != 0:
        print(f"[WARN] tradedates 失败: {ret.ErrorMsg}, 使用原日期")
        return date_str
    dates = ret.Data if hasattr(ret, 'Data') else list(ret)
    if not dates:
        return date_str
    last = str(dates[-1])
    # 标准化为 YYYY-MM-DD
    last = last.replace("/", "-")
    if len(last) == 8 and last.isdigit():
        last = f"{last[:4]}-{last[4:6]}-{last[6:8]}"
    return last


def get_hs300_constituents(c, trade_date):
    """取沪深300成分股 (代码 905001003)"""
    ret = c.sector("905001003", trade_date, "Ispandas=1")
    # Ispandas=1 时, 成功返回直接是 DataFrame; 失败才是 EmQuantData
    if hasattr(ret, 'ErrorCode'):
        raise RuntimeError(f"取沪深300成分股失败: {ret.ErrorMsg}")
    df = ret  # DataFrame
    print(f"[OK] 沪深300成分股 {len(df)} 只 (基准日 {trade_date})")
    # Choice sector 返回的 DataFrame 通常有列: CODE, NAME, DATE
    # 我们要的是代码列表
    codes = []
    for col in ['CODE', 'SECUCODE', 'code']:
        if col in df.columns:
            codes = df[col].dropna().astype(str).tolist()
            break
    if not codes:
        # 兜底: 用 index
        codes = df.index.get_level_values(0).unique().tolist() if isinstance(df.index, pd.MultiIndex) else df.index.tolist()
    return codes


def fetch_css_factors(c, codes, trade_date):
    """通过 c.css 拉截面因子: PETTM, PBLF, ROETTM, LIQMV"""
    indicators = "PETTM,PBLF,ROETTM,LIQMV"
    code_str = ",".join(codes)
    ret = c.css(code_str, indicators, f"TradeDate={trade_date},Ispandas=1")
    if hasattr(ret, 'ErrorCode'):
        raise RuntimeError(f"c.css 拉因子失败: {ret.ErrorMsg}")
    df = ret  # 索引应为 CODES, 列为 indicators
    print(f"[OK] CSS 因子拉取完成, shape={df.shape}")
    print(f"     列名: {list(df.columns)}")
    return df


def fetch_momentum(c, codes, trade_date):
    """拉过去30个交易日复权收盘价,用于计算 REV_1M (1月反转)"""
    # 取 trade_date 往前 35 天的日历区间,保证有 ~21 个交易日数据
    end = datetime.strptime(trade_date, "%Y-%m-%d")
    start = (end - timedelta(days=45)).strftime("%Y-%m-%d")
    code_str = ",".join(codes)
    ret = c.csd(code_str, "CLOSE", start, trade_date,
                "adjustflag=2,period=1,Ispandas=1")
    if hasattr(ret, 'ErrorCode'):
        raise RuntimeError(f"c.csd 拉K线失败: {ret.ErrorMsg}")
    df = ret
    print(f"[OK] CSD K线拉取完成, shape={df.shape}")
    print(f"     索引: {df.index.names}, 列: {list(df.columns)}")

    # df 是 MultiIndex (CODES, DATES) 或 (DATES, CODES), 检测一下
    if isinstance(df.index, pd.MultiIndex):
        # 重塑为 wide: 日期为行, 代码为列
        # 找出哪个 level 是 code
        lvl0_vals = df.index.get_level_values(0).unique()
        if any('.' in str(v) for v in lvl0_vals[:3]):
            # level 0 是代码
            close_wide = df['CLOSE'].unstack(level=0)
        else:
            close_wide = df['CLOSE'].unstack(level=1)
    else:
        close_wide = df

    close_wide = close_wide.sort_index()
    # 计算 1 月收益率 = 最后一天 / 21日前 - 1
    if len(close_wide) < 21:
        print(f"[WARN] K线数据只有 {len(close_wide)} 行, 不足21日, 用首尾计算")
        mom_1m = close_wide.iloc[-1] / close_wide.iloc[0] - 1
    else:
        mom_1m = close_wide.iloc[-1] / close_wide.iloc[-21] - 1

    return mom_1m.rename("REV_1M_raw")


def build_factor_table(css_df, mom_series, trade_date):
    """组装最终因子表"""
    df = css_df.copy()

    # 索引规整: 拿到 code 列
    if isinstance(df.index, pd.MultiIndex):
        df = df.reset_index()
    if 'CODES' in df.columns:
        df = df.set_index('CODES')
    elif 'CODE' in df.columns:
        df = df.set_index('CODE')

    # 合并动量
    df = df.join(mom_series, how='left')

    # ===== 计算因子 =====
    # 价值: EP = 1 / PETTM, BP = 1 / PBLF
    df['EP'] = 1.0 / df['PETTM'].where(df['PETTM'] > 0)  # 负PE无意义,置NaN
    df['BP'] = 1.0 / df['PBLF'].where(df['PBLF'] > 0)
    # 质量
    df['ROE'] = df['ROETTM']
    # 规模 (取负): -ln(流通市值)
    df['SIZE'] = -np.log(df['LIQMV'].where(df['LIQMV'] > 0))
    # 反转 (取负: 跌得多的得分高)
    df['REV1M'] = -df['REV_1M_raw']

    # 因子列
    factor_cols = ['EP', 'BP', 'ROE', 'SIZE', 'REV1M']

    # ===== 标准化: 去极值 + Z-score =====
    def winsorize_zscore(s):
        s = s.copy()
        med = s.median()
        mad = (s - med).abs().median()
        if mad == 0 or pd.isna(mad):
            return (s - s.mean()) / (s.std() + 1e-9)
        s = s.clip(med - 5*mad, med + 5*mad)
        return (s - s.mean()) / (s.std() + 1e-9)

    for col in factor_cols:
        df[col + '_z'] = winsorize_zscore(df[col])

    # 等权合成总分
    z_cols = [c + '_z' for c in factor_cols]
    df['SCORE'] = df[z_cols].mean(axis=1)

    # 截止字段排序
    output_cols = (['PETTM', 'PBLF', 'ROETTM', 'LIQMV', 'REV_1M_raw']
                   + factor_cols + z_cols + ['SCORE'])
    output_cols = [c for c in output_cols if c in df.columns]
    df = df[output_cols].copy()
    df['TRADE_DATE'] = trade_date
    return df


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--date", default=None, help="交易日 YYYY-MM-DD, 默认最近交易日")
    parser.add_argument("--limit", type=int, default=None, help="只取前N只股票(调试用)")
    args = parser.parse_args()

    c = login()
    try:
        trade_date = resolve_trade_date(c, args.date)
        print(f"[INFO] 使用交易日: {trade_date}")

        codes = get_hs300_constituents(c, trade_date)
        if args.limit:
            codes = codes[:args.limit]
            print(f"[INFO] 调试模式: 限制为 {len(codes)} 只")

        # 拉截面因子
        css_df = fetch_css_factors(c, codes, trade_date)

        # 拉动量
        mom_series = fetch_momentum(c, codes, trade_date)

        # 合成因子表
        factor_df = build_factor_table(css_df, mom_series, trade_date)

        # 输出
        date_tag = trade_date.replace("-", "")
        csv_path = os.path.join(OUT_DIR, f"factors_hs300_{date_tag}.csv")
        pq_path = os.path.join(OUT_DIR, f"factors_hs300_{date_tag}.parquet")
        factor_df.to_csv(csv_path, encoding='utf-8-sig')
        try:
            factor_df.to_parquet(pq_path)
        except Exception as e:
            print(f"[WARN] parquet 保存失败(可能缺 pyarrow): {e}")

        print(f"\n[DONE] 因子表保存至:")
        print(f"  - {csv_path}")
        print(f"  - {pq_path}")
        print(f"\n=== 因子表预览 (前10行,Top by SCORE) ===")
        print(factor_df.nlargest(10, 'SCORE').to_string())
        print(f"\n=== 描述统计 ===")
        print(factor_df.describe().to_string())

    finally:
        try:
            from EmQuantAPI import c as _c
            _c.stop()
            print("[OK] Choice 已登出")
        except Exception:
            pass


if __name__ == "__main__":
    main()
