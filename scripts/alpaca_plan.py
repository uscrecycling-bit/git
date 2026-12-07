"""自动识别 Alpaca 行情订阅档位（用户 2026-12-06：“自动升级”）。

免费档不能查最近 15 分钟的 SIP 数据，会返回 403（code 42210000）；Algo Trader Plus 返回 200。
只打印 plus / free，不打印密钥或返回内容。工作流据此自动提速：订阅一生效，下一轮就全速，不用改代码。
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

URL = "https://data.alpaca.markets/v2/stocks/SPY/trades/latest"


def classify(status: int) -> str:
    return "plus" if status == 200 else "free"


def detect(get=None) -> str:
    if not (os.getenv("APCA_API_KEY_ID") and os.getenv("APCA_API_SECRET_KEY")):
        return "free"
    from quant_lab import alpaca_data as ad

    if get is None:
        import requests
        get = requests.get
    try:
        r = get(URL, params={"feed": "sip"}, headers=ad._headers(), timeout=20)
        return classify(r.status_code)
    except Exception:  # 网络问题时保守按免费档跑
        return "free"


if __name__ == "__main__":
    print(detect())
