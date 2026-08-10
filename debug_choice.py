"""快速调试: 看 sector / css / csd 的真实返回结构"""
import os
from EmQuantAPI import c

CHOICE_USERNAME = os.environ.get("CHOICE_USERNAME")
CHOICE_PASSWORD = os.environ.get("CHOICE_PASSWORD")
if not CHOICE_USERNAME or not CHOICE_PASSWORD:
    raise RuntimeError("请先设置环境变量 CHOICE_USERNAME 和 CHOICE_PASSWORD")

ret = c.start(f"ForceLogin=1,UserName={CHOICE_USERNAME},Password={CHOICE_PASSWORD}")
print("Login:", ret.ErrorCode, ret.ErrorMsg)

try:
    # ===== 1. sector 沪深300 =====
    print("\n=== sector(905001003) Ispandas=1 ===")
    d1 = c.sector("905001003", "2024-12-31", "Ispandas=1")
    print("type:", type(d1).__name__)
    if hasattr(d1, 'shape'):
        print("shape:", d1.shape)
        print("columns:", list(d1.columns))
        print("index:", d1.index.names if hasattr(d1.index, 'names') else type(d1.index).__name__)
        print("head:\n", d1.head(8))
    else:
        print("ErrorCode:", d1.ErrorCode, d1.ErrorMsg)
        print("Codes[:5]:", d1.Codes[:5] if hasattr(d1, 'Codes') else None)
        print("Data:", d1.Data if hasattr(d1, 'Data') else None)

    # ===== 2. sector 不带 Ispandas =====
    print("\n=== sector(905001003) without Ispandas ===")
    d2 = c.sector("905001003", "2024-12-31")
    print("type:", type(d2).__name__)
    print("ErrorCode:", d2.ErrorCode if hasattr(d2, 'ErrorCode') else 'N/A')
    if hasattr(d2, 'Data'):
        data = d2.Data
        print("Data type:", type(data).__name__, "len:", len(data) if data else 0)
        if isinstance(data, list):
            print("Data[:10]:", data[:10])
        elif isinstance(data, dict):
            print("Keys[:5]:", list(data.keys())[:5])

    # ===== 3. css 测试: 3只大家熟悉的票 =====
    print("\n=== css test ===")
    d3 = c.css("600519.SH,000858.SZ,600036.SH",
               "PETTM,PBLF,ROETTM,LIQMV",
               "TradeDate=2024-12-31,Ispandas=1")
    print("type:", type(d3).__name__)
    if hasattr(d3, 'shape'):
        print("shape:", d3.shape, "columns:", list(d3.columns))
        print(d3)
    else:
        print("ErrorCode:", d3.ErrorCode, d3.ErrorMsg)

finally:
    c.stop()
