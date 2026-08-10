"""调试2: 找正确的 HS300 sector code + 正确的指标名"""
import os
from EmQuantAPI import c

CHOICE_USERNAME = os.environ.get("CHOICE_USERNAME")
CHOICE_PASSWORD = os.environ.get("CHOICE_PASSWORD")
if not CHOICE_USERNAME or not CHOICE_PASSWORD:
    raise RuntimeError("请先设置环境变量 CHOICE_USERNAME 和 CHOICE_PASSWORD")
c.start(f"ForceLogin=1,UserName={CHOICE_USERNAME},Password={CHOICE_PASSWORD}")

try:
    # ===== 测试 1: 几个候选 HS300 sector 代码 =====
    print("\n========== 寻找 HS300 sector 代码 ==========")
    for code in ["905001003", "001025", "B_001025", "904006", "B_001008",
                 "B_001017", "001017", "905001008", "905000300"]:
        ret = c.sector(code, "2024-12-31", "Ispandas=1")
        if hasattr(ret, 'shape'):
            print(f"  {code:15s} -> shape={ret.shape}  head: {list(ret.head(2).index)}")
        else:
            print(f"  {code:15s} -> ERR {ret.ErrorCode} {ret.ErrorMsg}")

    # ===== 测试 2: css 指标名 - 逐个指标测试 =====
    print("\n========== css 指标名测试 ==========")
    test_codes = "600519.SH,000858.SZ,600036.SH"
    for ind in ["PE", "PETTM", "PB", "PBLF", "PB_LF", "ROE",
                "ROEAVG", "ROETTM", "MV", "LIQMV", "TOTALMV", "CLOSE"]:
        ret = c.css(test_codes, ind, "TradeDate=2024-12-31,Ispandas=1")
        if hasattr(ret, 'shape'):
            print(f"  {ind:12s} -> OK shape={ret.shape}  values: {ret.iloc[:,0].tolist()}")
        else:
            print(f"  {ind:12s} -> ERR {ret.ErrorCode} {ret.ErrorMsg}")

    # ===== 测试 3: 通过指数代码取成分股 =====
    print("\n========== 通过 000300.SH 指数取成分股 ==========")
    # Choice 也支持用 sectorconstituent 或类似函数
    # 但通常 sector + 板块代码就行
    # 另外尝试 ctr - 专题报表里可能有成分股
    # 这里试试用 c.sectorquery 查 sectortree
    try:
        ret = c.sectorquery("0010", "Ispandas=1")  # 查板块树某节点
        if hasattr(ret, 'shape'):
            print(f"sectorquery shape={ret.shape}")
            print(ret.head(20))
    except Exception as e:
        print("sectorquery err:", e)

finally:
    c.stop()
