import os
from EmQuantAPI import c
choice_username = os.environ.get("CHOICE_USERNAME")
choice_password = os.environ.get("CHOICE_PASSWORD")
if not choice_username or not choice_password:
    raise RuntimeError("请先设置环境变量 CHOICE_USERNAME 和 CHOICE_PASSWORD")
c.start("ForceLogin=1,UserName=" + choice_username + ",Password=" + choice_password)
try:
    ret = c.csd("600519.SH,000858.SZ,600036.SH", "CLOSE",
                "2024-12-01", "2024-12-31",
                "adjustflag=2,period=1,Ispandas=1")
    print("type:", type(ret).__name__)
    print("shape:", ret.shape)
    print("index type:", type(ret.index).__name__)
    if hasattr(ret.index, 'names'):
        print("index names:", ret.index.names)
    print("columns:", list(ret.columns))
    print("\nhead(8):")
    print(ret.head(8))
    print("\ntail(3):")
    print(ret.tail(3))
finally:
    c.stop()
