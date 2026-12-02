"""逐笔主力资金回补（M4 简化版）：七大科技股，每天一行汇总，存 data/flow/<代码>.csv。

只存逐日汇总（成交额、主动净流入、大单/特大单净买、场外占比与大宗），不存原始逐笔。
免费档每分钟约 200 次请求，一天的逐笔要几十到上百次，所以分多次跑：
  - 从最近的交易日往回补，每次跑到时间预算（FLOW_BUDGET_MIN，默认 320 分钟）就停，已完成的天数随时落盘；
  - 下次再跑会接着补，直到 FLOW_START（默认一年前）。
用法：python scripts/flow_backfill.py [代码...]
"""
from __future__ import annotations

import os
import sys
import time
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from quant_lab import alpaca_data as ad  # noqa: E402

MAG7 = ["AAPL", "MSFT", "GOOGL", "AMZN", "META", "NVDA", "TSLA"]
DEST = ROOT / "data" / "flow"
COLS = ["收盘", "VWAP", "成交额", "主动净流入", "大单净买", "特大单净买", "场外占比", "场外大宗", "大宗均价",
        "大单买额", "大单买股", "大单卖额", "大单卖股"]


def load(tk: str) -> pd.DataFrame:
    p = DEST / f"{tk}.csv"
    if p.exists():
        d = pd.read_csv(p, index_col=0, parse_dates=True)
        return d[~d.index.duplicated()]
    return pd.DataFrame(columns=COLS, index=pd.DatetimeIndex([], name="日期"))


def main(tickers: list[str]):
    import main_force_report as mf

    if not ad.has_keys():
        print("需要 Alpaca 钥匙")
        return
    DEST.mkdir(parents=True, exist_ok=True)
    budget = float(os.getenv("FLOW_BUDGET_MIN", "320")) * 60
    start = pd.Timestamp(os.getenv("FLOW_START", (pd.Timestamp.today() - pd.Timedelta(days=365)).strftime("%Y-%m-%d")))
    t0 = time.time()
    todo = {}
    for tk in tickers:
        days = ad.daily(tk, start.strftime("%Y-%m-%d")).index
        have = set(load(tk).index.normalize())
        todo[tk] = [d for d in sorted(days, reverse=True) if d not in have]  # 新的先补
        print(f"{tk}：已有 {len(have)} 天，待补 {len(todo[tk])} 天", flush=True)
    done = 0
    while any(todo.values()) and time.time() - t0 < budget:
        for tk in tickers:  # 轮流补，保证每只都在增长
            if not todo[tk] or time.time() - t0 >= budget:
                continue
            d = todo[tk].pop(0)
            try:
                r = mf.day_stats(tk, d, step=1.0)
            except Exception as e:  # noqa: BLE001
                print(f"  {tk} {d.date()} 失败：{e}", flush=True)
                continue
            if not r:
                continue
            row = pd.DataFrame([r[0]]).set_index("日期")
            row.index = pd.to_datetime(row.index)
            cur = pd.concat([load(tk), row[COLS]]).sort_index()
            cur[~cur.index.duplicated(keep="last")].to_csv(DEST / f"{tk}.csv")
            done += 1
            if done % 20 == 0:
                print(f"  已补 {done} 天，用时 {(time.time()-t0)/60:.0f} 分钟", flush=True)
    left = sum(len(v) for v in todo.values())
    print(f"本次补了 {done} 天；还剩 {left} 天{'（下次继续）' if left else '（全部完成）'}")


if __name__ == "__main__":
    main([a.upper() for a in sys.argv[1:]] or MAG7)
