import os
from EmQuantAPI import c
choice_username = os.environ.get("CHOICE_USERNAME")
choice_password = os.environ.get("CHOICE_PASSWORD")
if not choice_username or not choice_password:
    raise RuntimeError("请先设置环境变量 CHOICE_USERNAME 和 CHOICE_PASSWORD")
c.start("ForceLogin=1,UserName=" + choice_username + ",Password=" + choice_password)
try:
    codes = "600519.SH,000858.SZ,600036.SH,601169.SH,601186.SH"
    for ind in ["ROETTM", "ROEAVG", "ROEDILUTED", "ROE", "ROEWA"]:
        ret = c.css(codes, ind, "TradeDate=2026-05-26,Ispandas=1")
        if hasattr(ret, 'ErrorCode'):
            print(f"{ind:12s} ERR {ret.ErrorMsg}")
        else:
            print(f"{ind:12s} OK shape={ret.shape}")
            print(ret.to_string())
            print("-" * 60)
finally:
    c.stop()
