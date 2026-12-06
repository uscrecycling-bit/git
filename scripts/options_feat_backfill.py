"""期权特征回补（ThetaData 免费档日终数据）：七大科技股 + SPY/QQQ，每周最后一个交易日一行，存 data/options_feat/<代码>.csv。
用户 2026-12-06：“接通”——每 6 小时自动跑，并按成交额自动扩充 THETA_AUTO_ADD 只（优先 Alpaca 期权历史还没覆盖的股票）。
ThetaData 的限速和 Alpaca 分开算，两边同时补。注意：回测仍以 Alpaca（data/options_hist）为准，这张表用于补覆盖和交叉核对。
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
    closes = {}
    for t in list(tickers):
        try:
            closes[t] = ad.daily(t, START)["Close"]
        except Exception as e:  # noqa: BLE001
            print(f"{t}：取不到股价（{type(e).__name__}），跳过", flush=True)
            if t in AUTO_ADDED:
                from quant_lab.auto_expand import record_failure  # noqa: PLC0415
                record_failure(DEST, t, f"股价 {type(e).__name__}")
            tickers.remove(t)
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


AUTO_ADDED: set[str] = set()


def default_tickers() -> list[str]:
    """核心 9 只 + 已开始补的 + 自动扩充（跳过 Alpaca 期权历史已覆盖的）。"""
    from quant_lab.auto_expand import next_batch  # noqa: PLC0415

    have = sorted(p.stem for p in DEST.glob("*.csv"))
    alpaca = [p.stem for p in (ROOT / "data" / "options_hist").glob("*.csv")]
    add = next_batch(DEST, TICKERS + have + alpaca, "THETA_AUTO_ADD", default=0)
    AUTO_ADDED.update(add)
    if add:
        print(f"[ThetaData] 自动扩充：{' '.join(add)}", flush=True)
    return list(dict.fromkeys(TICKERS + have + add))


if __name__ == "__main__":
    main([a.upper() for a in sys.argv[1:]] or default_tickers())
