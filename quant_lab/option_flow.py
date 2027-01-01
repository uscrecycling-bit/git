"""期权逐笔大单 → 每只股票每日派生汇总（Alpaca，免费档可用）。观察用，0 票。

- 成交额 = 价格 × 张数 × 100；单笔 ≥ 20 万美元算大单，≥ 200 万算超大单。没有合并拆单。
- 全链成交量和成交额来自当日快照日线；大单来自逐笔成交，只查当日成交额 ≥ 20 万的合约。
- Alpaca 不提供历史期权报价，**无法判断买卖方向**，所以只分看涨 / 看跌，不写“看多 / 看空”。
- 多腿按 Alpaca 官方条件码说明识别；多腿通常是价差、对冲或换仓，单独列出。
- 逐笔只在内存处理；合约表也按合约汇总，不输出单笔成交。
"""
from __future__ import annotations

import re

import pandas as pd

from quant_lab import alpaca_data as ad

BASE = "https://data.alpaca.markets/v1beta1/options"
BIG, ULTRA = 200_000, 2_000_000
LATE = pd.Timedelta(minutes=15)  # SPY、QQQ 等 ETF 期权交易到收盘后 15 分钟
OCC = re.compile(r"^([A-Z]+)(\d{6})([CP])(\d{8})$")  # 只收标准合约；调整合约乘数可能不是 100
DAILY = ["session_date", "ticker", "call_volume", "put_volume", "pc_volume", "call_premium", "put_premium", "pc_premium",
         "big_trades", "big_premium", "big_call_premium", "big_put_premium", "ultra_trades", "multileg_premium",
         "multileg_share", "single_call_premium", "single_put_premium"]


def parse(symbol: str) -> dict | None:
    m = OCC.match(symbol)
    if not m:
        return None
    return {"expiration": f"20{m[2][:2]}-{m[2][2:4]}-{m[2][4:]}", "right": m[3], "strike": int(m[4]) / 1000}


def condition_sets(meta: dict[str, str]) -> tuple[set[str], set[str]]:
    """(多腿, 作废) 条件码；按官方文字说明识别，不写死字母。只能剔除作废通知本身，被作废的原单可能仍在。"""
    multi = {k for k, v in meta.items() if re.search(r"multi|stock.?option", str(v), re.I)}
    void = {k for k, v in meta.items() if re.search(r"cancel|^CANC\b", str(v), re.I)}
    return multi, void


def chain(underlying: str, day: str, session=None, feed: str = "indicative") -> dict[str, dict]:
    """当日有成交的标准合约：{合约: {volume, premium}}。快照日线不是目标日的一律不收。

    indicative 免费但晚 15 分钟；盘中要用 opra（Algo Trader Plus）。
    """
    out = {}
    for page in ad._paged(f"{BASE}/snapshots/{underlying}", {"feed": feed, "limit": 1000}, "snapshots", session):
        for sym, snap in (page or {}).items():
            bar = (snap or {}).get("dailyBar") or {}
            if not bar.get("v") or not parse(sym) or str(pd.Timestamp(bar["t"]).tz_convert(ad.NY).date()) != day:
                continue
            out[sym] = {"volume": bar["v"], "premium": bar["v"] * float(bar.get("vw") or bar["c"]) * 100}
    return out


def _codes_set(raw) -> set[str]:
    if raw is None or raw == "":
        return set()
    if isinstance(raw, str):
        return {c for c in raw if c.strip()} if "," not in raw and " " not in raw else {c.strip() for c in raw.replace(" ", ",").split(",") if c.strip()}
    try:
        return {str(c) for c in raw if str(c).strip()}
    except TypeError:
        return {str(raw)}


def option_trades(
    symbols: list[str],
    bounds,
    multi: set[str],
    void: set[str],
    session=None,
    *,
    min_premium: float = 0.0,
    keep_void: bool = False,
) -> list[dict]:
    """Raw option prints with exchange / trade id when the feed provides them.

    min_premium=0 keeps sub-threshold legs for OCIM-01. Display paths still use big_trades().
    """
    out = []
    for i in range(0, len(symbols), 100):
        params = {"symbols": ",".join(symbols[i:i + 100]), "start": ad._iso(bounds[0]), "end": ad._iso(bounds[1] + LATE), "limit": 10000}
        for page in ad._paged(f"{BASE}/trades", params, "trades", session):
            for sym, rows in (page or {}).items():
                for r in rows:
                    premium = r["p"] * r["s"] * 100
                    codes = _codes_set(r.get("c"))
                    if premium < float(min_premium):
                        continue
                    if (codes & void) and not keep_void:
                        continue
                    trade_id = r.get("i", r.get("id", r.get("trade_id")))
                    report_ts = r.get("r", r.get("report_ts", r.get("reportTime")))
                    out.append({
                        "symbol": sym,
                        "premium": float(premium),
                        "size": r["s"],
                        "multi": bool(codes & multi),
                        "time": r.get("t"),
                        "price": r["p"],
                        "codes": "".join(sorted(codes)),
                        "exchange": r.get("x"),
                        "trade_id": None if trade_id in (None, "") else str(trade_id),
                        "report_ts": report_ts,
                    })
    return out


def big_trades(symbols: list[str], bounds, multi: set[str], void: set[str], session=None) -> list[dict]:
    out = []
    for i in range(0, len(symbols), 100):
        params = {"symbols": ",".join(symbols[i:i + 100]), "start": ad._iso(bounds[0]), "end": ad._iso(bounds[1] + LATE), "limit": 10000}
        try:
            from quant_lab.alpaca_tier import option_feed
            params["feed"] = option_feed()
        except Exception:
            pass
        for page in ad._paged(f"{BASE}/trades", params, "trades", session):
            for sym, rows in (page or {}).items():
                for r in rows:
                    premium = r["p"] * r["s"] * 100
                    codes = r.get("c") or ""
                    codes = set(codes if isinstance(codes, list) else [codes])
                    if premium < BIG or codes & void:
                        continue
                    trade_id = r.get("i", r.get("id", r.get("trade_id")))
                    out.append({"symbol": sym, "premium": float(premium), "size": r["s"], "multi": bool(codes & multi),
                                "time": r.get("t"), "price": r["p"], "codes": "".join(sorted(str(c) for c in codes)),
                                "exchange": r.get("x"),
                                "trade_id": None if trade_id in (None, "") else str(trade_id)})
    return out


def summarize(ticker: str, day: str, contracts: dict[str, dict], trades: list[dict]) -> dict:
    def side(rows, right, key):
        return float(sum(r[key] for s, r in rows if parse(s)["right"] == right))
    ch = list(contracts.items())
    big = [(t["symbol"], t) for t in trades]
    single = [x for x in big if not x[1]["multi"]]
    total = sum(t["premium"] for t in trades)
    multi = sum(t["premium"] for t in trades if t["multi"])
    cv, pv, cp, pp = side(ch, "C", "volume"), side(ch, "P", "volume"), side(ch, "C", "premium"), side(ch, "P", "premium")
    values = [day, ticker, int(cv), int(pv), round(pv / cv, 4) if cv else None, round(cp), round(pp), round(pp / cp, 4) if cp else None,
              len(trades), round(total), round(side(big, "C", "premium")), round(side(big, "P", "premium")),
              sum(t["premium"] >= ULTRA for t in trades), round(multi), round(multi / total, 4) if total else None,
              round(side(single, "C", "premium")), round(side(single, "P", "premium"))]
    return dict(zip(DAILY, values, strict=True))


def by_contract(ticker: str, day: str, trades: list[dict], contracts: dict[str, dict], top: int = 10) -> list[dict]:
    if not trades:
        return []
    d = pd.DataFrame(trades)
    d["multi_premium"] = d["premium"].where(d["multi"], 0.0)
    g = d.groupby("symbol").agg(big_trades=("premium", "size"), big_contracts=("size", "sum"), big_premium=("premium", "sum"),
                                multi_premium=("multi_premium", "sum")).sort_values("big_premium", ascending=False).head(top)
    return [{"session_date": day, "ticker": ticker, "symbol": s, **parse(s), "big_trades": int(r.big_trades),
             "big_contracts": int(r.big_contracts), "big_premium": round(r.big_premium), "multileg_share": round(r.multi_premium / r.big_premium, 4),
             "day_volume": int(contracts[s]["volume"])} for s, r in g.iterrows()]


def build(ticker: str, day: str, bounds, multi: set[str], void: set[str], session=None) -> tuple[dict, list[dict]]:
    contracts = chain(ticker, day, session)
    if not contracts:
        raise ValueError("快照里没有目标日的期权成交")
    hot = [s for s, v in contracts.items() if v["premium"] >= BIG]
    trades = big_trades(hot, bounds, multi, void, session)
    return summarize(ticker, day, contracts, trades), by_contract(ticker, day, trades, contracts)
