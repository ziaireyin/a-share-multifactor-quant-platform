"""
多因子选股 - 因子快照拉取脚本 v2
=====================================
v2 改动:
  - 用全A股(001004)取股池, 按总市值排序取前N只(默认300), 替代HS300
  - 因子列改为已验证可用的: PETTM / PB / ROETTM / MV
  - 修复 css 返回 DataFrame 含 DATES 列的解析
  - 修复 sector 返回索引为 CODES 的取代码方式

5 个因子:
    1. EP    = 1/PETTM   (价值)
    2. BP    = 1/PB      (价值)
    3. ROE   = ROETTM    (质量)
    4. SIZE  = -ln(MV)   (规模, 取负)
    5. REV1M = -过去1月复权收益率 (反转)
"""

import os
import argparse
from datetime import datetime, timedelta

import numpy as np
import pandas as pd

CHOICE_USERNAME = os.environ.get("CHOICE_USERNAME")
CHOICE_PASSWORD = os.environ.get("CHOICE_PASSWORD")
OUT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")
os.makedirs(OUT_DIR, exist_ok=True)


def login():
    if not CHOICE_USERNAME or not CHOICE_PASSWORD:
        raise RuntimeError("请先设置环境变量 CHOICE_USERNAME 和 CHOICE_PASSWORD")
    from EmQuantAPI import c
    ret = c.start(f"ForceLogin=1,UserName={CHOICE_USERNAME},Password={CHOICE_PASSWORD}")
    if ret.ErrorCode != 0:
        raise RuntimeError(f"Choice 登录失败: {ret.ErrorCode} {ret.ErrorMsg}")
    print("[OK] Choice 登录成功")
    return c


def resolve_trade_date(c, date_str=None):
    if date_str is None:
        date_str = datetime.today().strftime("%Y-%m-%d")
    start = (datetime.strptime(date_str, "%Y-%m-%d") - timedelta(days=15)).strftime("%Y-%m-%d")
    ret = c.tradedates(start, date_str, "period=1,order=1,market=CNSESH")
    dates = ret.Data if hasattr(ret, 'Data') else list(ret)
    if not dates:
        return date_str
    last = str(dates[-1]).replace("/", "-")
    if len(last) == 8 and last.isdigit():
        last = f"{last[:4]}-{last[4:6]}-{last[6:8]}"
    return last


def get_all_a_share(c, trade_date):
    """取全部A股 (sector code 001004), 返回代码列表"""
    ret = c.sector("001004", trade_date, "Ispandas=1")
    if hasattr(ret, 'ErrorCode'):
        raise RuntimeError(f"取全A股失败: {ret.ErrorMsg}")
    # ret 索引名是 CODES
    codes = ret.index.tolist()
    # 过滤掉非A股代码(如指数/B股/退市), 只保留 .SH/.SZ 的6位数字
    codes = [code for code in codes
             if (code.endswith('.SH') or code.endswith('.SZ'))
             and code[:6].isdigit()
             and (code.startswith('60') or code.startswith('00')
                  or code.startswith('30') or code.startswith('68'))]
    print(f"[OK] 全A股(已过滤) {len(codes)} 只 (基准日 {trade_date})")
    return codes


def call_css_chunked(c, codes, indicators, trade_date, chunk_size=500):
    """css 分批调用, 避免单次过多.
    返回 DataFrame: index=code, columns=indicators"""
    all_parts = []
    for i in range(0, len(codes), chunk_size):
        chunk = codes[i:i+chunk_size]
        code_str = ",".join(chunk)
        ret = c.css(code_str, indicators, f"TradeDate={trade_date},Ispandas=1")
        if hasattr(ret, 'ErrorCode'):
            print(f"  [WARN] css chunk {i}-{i+len(chunk)} 失败: {ret.ErrorMsg}, 跳过")
            continue
        all_parts.append(ret)
        print(f"  css chunk {i:5d}-{i+len(chunk):5d} OK, shape={ret.shape}")
    if not all_parts:
        raise RuntimeError("所有 css 调用都失败")
    df = pd.concat(all_parts, axis=0)
    # 去掉 DATES 列
    if 'DATES' in df.columns:
        df = df.drop(columns=['DATES'])
    return df


def call_csd_chunked(c, codes, indicator, start, end, options, chunk_size=300):
    """csd 分批调用, 拼接为 wide 格式 (index=date, columns=code)"""
    all_parts = []
    for i in range(0, len(codes), chunk_size):
        chunk = codes[i:i+chunk_size]
        code_str = ",".join(chunk)
        ret = c.csd(code_str, indicator, start, end, options + ",Ispandas=1")
        if hasattr(ret, 'ErrorCode'):
            print(f"  [WARN] csd chunk {i}-{i+len(chunk)} 失败: {ret.ErrorMsg}, 跳过")
            continue
        # ret 是扁平 DataFrame: index=CODES(重复), 列=[DATES, indicator]
        flat = ret.reset_index()  # index 的列名通常是 'CODES'
        code_col = 'CODES' if 'CODES' in flat.columns else flat.columns[0]
        val_col = indicator if indicator in flat.columns else flat.columns[-1]
        wide = flat.pivot(index='DATES', columns=code_col, values=val_col)
        wide = wide.apply(pd.to_numeric, errors='coerce')
        all_parts.append(wide)
        print(f"  csd chunk {i:5d}-{i+len(chunk):5d} OK, wide shape={wide.shape}")
    if not all_parts:
        raise RuntimeError("所有 csd 调用都失败")
    df = pd.concat(all_parts, axis=1)
    df.index = pd.to_datetime(df.index)
    df = df.sort_index()
    return df


def winsorize_zscore(s):
    """中位数MAD去极值 + zscore"""
    s = pd.to_numeric(s, errors='coerce')
    med = s.median()
    mad = (s - med).abs().median()
    if mad and not pd.isna(mad):
        s = s.clip(med - 5*mad, med + 5*mad)
    return (s - s.mean()) / (s.std() + 1e-9)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--date", default=None)
    parser.add_argument("--top", type=int, default=300, help="按市值取前N只 (默认300)")
    parser.add_argument("--limit", type=int, default=None, help="调试: 只取前N只全A股")
    args = parser.parse_args()

    c = login()
    try:
        trade_date = resolve_trade_date(c, args.date)
        print(f"[INFO] 交易日: {trade_date}")

        # 1. 全A股
        all_codes = get_all_a_share(c, trade_date)
        if args.limit:
            all_codes = all_codes[:args.limit]
            print(f"[INFO] 调试限制: {len(all_codes)} 只")

        # 2. 拉市值, 取 top N
        print("\n[STEP] 拉市值,筛选股池...")
        mv_df = call_css_chunked(c, all_codes, "MV", trade_date)
        mv_df['MV'] = pd.to_numeric(mv_df['MV'], errors='coerce')
        mv_df = mv_df.dropna().sort_values('MV', ascending=False)
        pool = mv_df.head(args.top).index.tolist()
        print(f"[OK] 股池: 市值前 {len(pool)} 只 "
              f"(市值范围 {mv_df['MV'].iloc[args.top-1]/1e8:.1f}亿 ~ "
              f"{mv_df['MV'].iloc[0]/1e8:.1f}亿)")

        # 3. 拉截面因子
        print("\n[STEP] 拉截面因子 PETTM/PB/ROETTM...")
        # 注: 此账号 ROETTM 返回全空, 用 ROEAVG (加权平均 ROE) 替代
        css_df = call_css_chunked(c, pool, "PETTM,PB,ROEAVG", trade_date)
        css_df = css_df.apply(pd.to_numeric, errors='coerce')

        # 4. 拉过去 ~30 个交易日复权 CLOSE, 计算 1月收益
        print("\n[STEP] 拉过去30日复权CLOSE,计算反转因子...")
        end = trade_date
        start = (datetime.strptime(end, "%Y-%m-%d") - timedelta(days=45)).strftime("%Y-%m-%d")
        close_wide = call_csd_chunked(c, pool, "CLOSE", start, end,
                                      "adjustflag=2,period=1")
        if len(close_wide) >= 21:
            mom = close_wide.iloc[-1] / close_wide.iloc[-21] - 1
        else:
            mom = close_wide.iloc[-1] / close_wide.iloc[0] - 1
            print(f"[WARN] K线只有{len(close_wide)}行, 用首尾算")
        mom.name = "RET_1M"

        # 5. 组装因子表
        print("\n[STEP] 组装因子表...")
        mv_series = mv_df.loc[pool, 'MV']
        df = css_df.join(mv_series).join(mom)

        # 原始因子
        df['EP'] = 1.0 / df['PETTM'].where(df['PETTM'] > 0)
        df['BP'] = 1.0 / df['PB'].where(df['PB'] > 0)
        df['ROE'] = df['ROEAVG']
        df['SIZE'] = -np.log(df['MV'].where(df['MV'] > 0))
        df['REV1M'] = -df['RET_1M']

        # 标准化
        factor_cols = ['EP', 'BP', 'ROE', 'SIZE', 'REV1M']
        for col in factor_cols:
            df[col + '_z'] = winsorize_zscore(df[col])

        df['SCORE'] = df[[c + '_z' for c in factor_cols]].mean(axis=1)
        df['TRADE_DATE'] = trade_date

        # 6. 输出
        date_tag = trade_date.replace("-", "")
        csv_path = os.path.join(OUT_DIR, f"factors_top{args.top}_{date_tag}.csv")
        df.to_csv(csv_path, encoding='utf-8-sig')
        try:
            pq_path = os.path.join(OUT_DIR, f"factors_top{args.top}_{date_tag}.parquet")
            df.to_parquet(pq_path)
            print(f"[OK] 保存: {pq_path}")
        except Exception as e:
            print(f"[WARN] parquet 保存失败: {e}")
        print(f"[OK] 保存: {csv_path}")

        # 预览
        print(f"\n=== Top 10 by SCORE ===")
        cols_show = ['MV', 'PETTM', 'PB', 'ROE', 'RET_1M', 'SCORE']
        cols_show = [c for c in cols_show if c in df.columns]
        print(df.nlargest(10, 'SCORE')[cols_show].to_string())
        print(f"\n=== Bottom 10 by SCORE ===")
        print(df.nsmallest(10, 'SCORE')[cols_show].to_string())
        print(f"\n=== 描述统计 (主要因子原始值) ===")
        print(df[['PETTM', 'PB', 'ROE', 'MV', 'RET_1M']].describe().to_string())

    finally:
        try:
            from EmQuantAPI import c as _c
            _c.stop()
            print("[OK] Choice 已登出")
        except Exception:
            pass


if __name__ == "__main__":
    main()
