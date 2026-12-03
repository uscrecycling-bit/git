"""期权特征回补（ThetaData 免费档日终数据）：七大科技股 + SPY/QQQ，每周最后一个交易日一行，存 data/options_feat/<代码>.csv。
只存算好的特征（IV 价差、偏斜、ATM IV、看跌/看涨比、GEX），不存原始期权数据。可续跑；时间预算 OPT_BUDGET_MIN。
需要已启动的 Theta Terminal v3。
"""
from __future__ import annotations

import os
import sys
import time
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from quant_lab import alpaca_data as ad  # noqa: E402
from quant_lab import thetadata as td  # noqa: E402

TICKERS = ["AAPL", "MSFT", "GOOGL", "AMZN", "META", "NVDA", "TSLA", "SPY", "QQQ"]
DEST = ROOT / "data" / "options_feat"
START = os.getenv("OPT_START", "2023-06-01")


def main(tickers):
    DEST.mkdir(parents=True, exist_ok=True)
    budget, t0 = float(os.getenv("OPT_BUDGET_MIN", "320")) * 60, time.time()
    closes = {t: ad.daily(t, START)["Close"] for t in tickers}
    todo = {}
    for t in tickers:
        c = closes[t]
        weekly = c.groupby(c.index.to_period("W")).tail(1).index
        p = DEST / f"{t}.csv"
        have = set(pd.read_csv(p, parse_dates=["date"])["date"]) if p.exists() else set()
        todo[t] = [d for d in sorted(weekly, reverse=True) if d not in have]
        print(f"{t}：待补 {len(todo[t])} 周", flush=True)
    n = 0
    while any(todo.values()) and time.time() - t0 < budget:
        for t in tickers:
            if not todo[t] or time.time() - t0 >= budget:
                continue
            d = todo[t].pop(0)
            try:
                ch = td.option_eod_chain(t, d)
                try:  # 免费档可能没有未平仓量接口（403），没有就只算报价类特征
                    oi = td.option_oi_chain(t, d)
                except Exception as e:  # noqa: BLE001
                    if n == 0 and not getattr(main, "_oi_warned", False):
                        print(f"  未平仓量取不到（{e}），只算 IV 价差、偏斜、ATM IV、看跌/看涨成交量比", flush=True)
                        main._oi_warned = True
                    oi = None
                f = td.chain_features(ch, oi, float(closes[t].loc[d]), d)
            except Exception as e:  # noqa: BLE001
                print(f"  {t} {d.date()} 失败：{e}", flush=True)
                continue
            row = pd.DataFrame([{"date": d, "close": float(closes[t].loc[d]), **f}])
            p = DEST / f"{t}.csv"
            cur = pd.concat([pd.read_csv(p, parse_dates=["date"]) if p.exists() else pd.DataFrame(), row])
            cur.drop_duplicates("date", keep="last").sort_values("date").to_csv(p, index=False)
            n += 1
            if n % 20 == 0:
                print(f"  已补 {n}，用时 {(time.time()-t0)/60:.0f} 分钟", flush=True)
    print(f"本次补了 {n} 个（股票×周）；还剩 {sum(len(v) for v in todo.values())}")


if __name__ == "__main__":
    main([a.upper() for a in sys.argv[1:]] or TICKERS)
