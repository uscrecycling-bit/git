"""暗池（场外）方向估算试点：python scripts/darkpool_direction.py [日期] TSLA [NVDA ...]

日期留空 = 最近一个完整交易日。只写派生汇总：
  data/darkpool/direction_daily.csv      每股每日一行（幂等：同日同股覆盖）
  data/darkpool/direction_levels/<T>.csv 真实逐笔价档的买/卖/未知成交额
原始逐笔和报价只在内存中处理，不落盘。观察用，0 票。
"""
from __future__ import annotations

import re
import sys
import time
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from quant_lab import alpaca_data as ad  # noqa: E402
from quant_lab import darkpool_direction as dd  # noqa: E402
from quant_lab import sip_sessions as ss  # noqa: E402

OUT = ROOT / "data" / "darkpool" / "direction_daily.csv"
LEVELS = ROOT / "data" / "darkpool" / "direction_levels"


def upsert(path: Path, new: pd.DataFrame, keys: list[str]) -> None:
    if path.exists() and path.stat().st_size:
        old = pd.read_csv(path)
        new = pd.concat([old, new], ignore_index=True)
    new = new.drop_duplicates(keys, keep="last").sort_values(keys)
    path.parent.mkdir(parents=True, exist_ok=True)
    new.to_csv(path, index=False)


def run(day, tickers, days: int = 1):
    sched = ss.completed_sessions(ss.session_schedule(pd.Timestamp.now(tz=ad.NY) - pd.Timedelta(days=max(10, days * 2)), pd.Timestamp.now(tz=ad.NY)))
    if not sched:
        print("没有完整交易日")
        return 1
    if day:
        targets = [pd.Timestamp(day)]
    else:
        targets = sorted(sched)[-days:]
    code = 0
    for d in targets:
        if d not in sched:
            print(f"{d.date()} 不是已完成的交易日")
            code = 1
            continue
        code |= run_day(d, sched[d], tickers)
    return code


def run_day(day, bounds, tickers):
    rows, bad = [], 0
    for t in tickers:
        t0 = time.time()
        try:
            tr = ss.session_trades(t, bounds)
            off = dd.eligible_off_exchange(tr)
            q = dd.quotes(t, bounds[0] - pd.Timedelta(seconds=5), bounds[1] + pd.Timedelta(seconds=1))
            m = dd.match_quotes(off, q)
        except Exception as exc:  # 只记录状态码，不打印 URL 或密钥
            print(f"{t}: 失败 {ss.fetch_error(exc)}")
            bad += 1
            continue
        s = dd.daily_summary(m, day, t)
        s["available_at"] = str(bounds[1] + pd.Timedelta(minutes=16))
        s["quotes_n"] = int(len(q))
        s["runtime_s"] = round(time.time() - t0, 1)
        rows.append(s)
        lv = dd.price_levels(m, day, t)
        if len(lv):
            upsert(LEVELS / f"{t}.csv", lv, ["session_date", "level"])
        print(f"{t} {day.date()}: 场外 ${s['off_notional']/1e6:,.0f}M，主动买 ${s['estimated_buy_notional']/1e6:,.0f}M，"
              f"主动卖 ${s['estimated_sell_notional']/1e6:,.0f}M，未知 ${s['unknown_notional']/1e6:,.0f}M，"
              f"可分类 {s['classified_notional_fraction']:.1%}，报价 {len(q):,} 条，用时 {s['runtime_s']}s")
    if rows:
        upsert(OUT, pd.DataFrame(rows), ["session_date", "ticker"])
    return 1 if bad and not rows else 0


if __name__ == "__main__":
    args = sys.argv[1:]
    day = args.pop(0) if args and re.fullmatch(r"\d{4}-\d{2}-\d{2}", args[0]) else None
    import os
    tickers = [a.upper() for a in args] or ["TSLA"]
    if tickers == ["RESONANCE"]:
        from quant_lab.darkpool_direction_study import resonance_universe
        tickers = resonance_universe(ROOT)
        if not tickers:
            print("共振榜没有共振股票")
            sys.exit(1)
    sys.exit(run(day, tickers, int(os.getenv("DP_DAYS", "1") or 1)))
