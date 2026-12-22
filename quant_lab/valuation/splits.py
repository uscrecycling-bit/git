"""拆股口径。价格库的 RawClose 已按拆股调整，SEC 股数是申报当时的口径；两者相乘前必须把股数换到同一口径，
否则后来拆股的公司（多为大涨过的）在历史里会被误判为“极便宜”，等于用了未来信息（2026-12-22 发现，见 examples/72_split_bias_audit.py）。"""
from __future__ import annotations

import os

import numpy as np
import pandas as pd

NICE = np.array([1.5, 2, 3, 4, 5, 6, 7, 8, 10, 15, 20, 25, 30, 50])
NICE = np.r_[NICE, 1 / NICE]


def from_alpaca(tickers: list[str], start: str = "2009-01-01") -> pd.DataFrame:
    """Alpaca corporate actions（现有授权）：代码、除权日、倍数（新股数 ÷ 旧股数）。"""
    import requests

    h = {"APCA-API-KEY-ID": os.environ["APCA_API_KEY_ID"], "APCA-API-SECRET-KEY": os.environ["APCA_API_SECRET_KEY"]}
    out = []
    for i in range(0, len(tickers), 100):
        q = {"symbols": ",".join(t.replace("-", ".") for t in tickers[i:i + 100]), "types": "forward_split,reverse_split", "start": start,
             "end": f"{pd.Timestamp.today():%Y-%m-%d}", "limit": 1000}
        while True:
            r = requests.get("https://data.alpaca.markets/v1/corporate-actions", params=q, headers=h, timeout=60)
            r.raise_for_status()
            j = r.json()
            for v in (j.get("corporate_actions") or {}).values():
                out += [(x["symbol"].replace(".", "-"), x["ex_date"], float(x["new_rate"]) / float(x["old_rate"])) for x in v if x.get("new_rate") and x.get("old_rate")]
            if not j.get("next_page_token"):
                break
            q["page_token"] = j["next_page_token"]
    return pd.DataFrame(out, columns=["代码", "除权日", "倍数"]).drop_duplicates().sort_values(["代码", "除权日"])


def from_shares(d: pd.DataFrame, col: str = "稀释股数") -> list[tuple[pd.Timestamp, float]]:
    """用申报股数的整数倍跳变推断拆股（核对用；加权股数在财报里会整体重述，所以跳变很干净）。
    要求：误差 <2.6%、跳变前后水平都能持续；倍数 <5 时总资产不能同时翻倍（排除并购换股）。返回 [(跳变后第一次申报日, 倍数)]。"""
    x = d.dropna(subset=[col]).sort_values("filed")
    v, f = x[col].to_numpy(float), pd.DatetimeIndex(x["filed"])
    a = x["总资产"].to_numpy(float) if "总资产" in x else np.full(len(x), np.nan)
    out = []
    for i in range(1, len(v)):
        if v[i - 1] <= 0 or v[i] <= 0:
            continue
        r = v[i] / v[i - 1]
        k = float(NICE[np.argmin(np.abs(np.log(NICE / r)))])
        if abs(np.log(r / k)) > 0.026 or 0.69 < r < 1.45:
            continue
        if abs(np.log(np.median(v[i:i + 3]) / np.median(v[max(0, i - 3):i]) / k)) > 0.2:
            continue
        if 1 < k < 5 and a[i - 1] > 0 and a[i] / a[i - 1] > 1.8:
            continue
        out.append((f[i], k))
    return out


def factor(events, asof) -> float:
    """asof 之后发生的拆股累计倍数：股数 × 它 = 今天的口径。events：[(日期, 倍数)]。"""
    t = pd.Timestamp(asof)
    return float(np.prod([k for d, k in events if pd.Timestamp(d) > t])) if len(events) else 1.0
