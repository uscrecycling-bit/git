"""今天的钱往哪边走：板块、规模、避险类 ETF 和重点股的盘中主动买卖差额（Alpaca SIP 实时）。观察用，0 票。

- 主动净额 = 场内成交按 tick rule 分买卖后的差额；场外成交方向不可靠，不计入。
- 每一笔成交都有买有卖，所以这不是“资金搬家”的记录，只说明哪边更主动。ETF 真正的申购赎回要收盘后才公布。
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor

import pandas as pd

from quant_lab import alpaca_data as ad
from quant_lab import sip_sessions as ss
from quant_lab.live_monitor import money, session

GROUPS = {
    "大盘": {"SPY": "标普500", "QQQ": "纳指100", "IWM": "小盘", "DIA": "道指"},
    "板块": {"XLK": "科技", "SMH": "半导体", "XLC": "通信", "XLY": "可选消费", "XLF": "金融", "XLI": "工业", "XLE": "能源",
           "XLV": "医疗", "XLP": "必需消费", "XLU": "公用事业", "XLB": "材料", "XLRE": "地产"},
    "避险": {"TLT": "长期国债", "IEF": "中期国债", "SGOV": "短期国债", "HYG": "高收益债", "GLD": "黄金", "SLV": "白银", "USO": "原油", "IBIT": "比特币"},
    "个股": {s: "" for s in ("NVDA", "MU", "TSLA", "SPCX", "VST", "GOOGL", "META", "MSFT", "AAPL", "AMZN", "AMD", "AVGO", "TSM", "GEV")},
}
BIG = 200_000


def one(symbol: str, bounds, end, prev: float | None, trades: pd.DataFrame | None = None) -> dict:
    t = ad.classify(ad.trades(symbol, bounds[0], end, session()) if trades is None else trades, bounds=(bounds[0], bounds[1]))
    ok = t[t["direction_eligible"]]
    if ok.empty:
        raise ValueError("没有成交")
    on = ok[~ok["off_exchange"]]
    big = on[on["dollars"] >= BIG]
    signed = on["side"] * on["dollars"]
    price = float(ok["price"].iloc[-1])
    recent = on.index >= end - pd.Timedelta(hours=1)
    return {"ticker": symbol, "chg": price / prev - 1 if prev else None, "net": float(signed.sum()),
            "share": float(signed.sum() / on["dollars"].sum()) if len(on) else 0.0,
            "big": float((big["side"] * big["dollars"]).sum()), "last_hour": float(signed[recent].sum()), "turnover": float(t["dollars"].sum())}


def collect(now: pd.Timestamp) -> dict:
    day = str(now.date())
    bounds = next(iter(ss.session_schedule(day, day).values()), None)
    if bounds is None or now <= bounds[0]:
        return {"status": "closed", "day": day}
    end = min(now, bounds[1])
    names = [s for g in GROUPS.values() for s in g]
    daily = ad.bars(names, now.normalize() - pd.Timedelta(days=10), now, session=session())
    prev = {s: d.loc[d.index < now.normalize(), "Close"] for s, d in daily.items()}

    def run(s):
        try:
            return one(s, bounds, end, float(prev[s].iloc[-1]) if s in prev and len(prev[s]) else None), ""
        except Exception as exc:
            return None, f"{s}（{ss.fetch_error(exc)}）"
    with ThreadPoolExecutor(4) as ex:
        got = list(ex.map(run, names))
    return {"status": "ok", "day": day, "end": end.strftime("%H:%M"), "rows": {r["ticker"]: r for r, _ in got if r}, "failed": [e for _, e in got if e]}


def signed_money(v: float) -> str:
    return f"{'+' if v >= 0 else '−'}{money(abs(v))}"


def render(r: dict) -> dict:
    if r["status"] != "ok":
        return {"push": False, "push_text": "", "text": f"{r['day']} 非交易时段。"}
    lines = [f"今日资金方向（{r['day'][5:]} 开盘–{r['end']} ET，主动买卖差额，美元）", "代码 涨跌｜主动净额（占成交）｜其中大单｜近一小时"]
    for group, members in GROUPS.items():
        rows = sorted((r["rows"][s] for s in members if s in r["rows"]), key=lambda x: -x["net"])
        lines += ["", f"【{group}】"]
        lines += [f"{members[x['ticker']]}{x['ticker']} {'—' if x['chg'] is None else format(x['chg'], '+.2%')}｜{signed_money(x['net'])}（{x['share']:+.1%}）"
                  f"｜{signed_money(x['big'])}｜{signed_money(x['last_hour'])}" for x in rows]
    if r["failed"]:
        lines += ["", "未读到：" + "；".join(r["failed"])]
    lines += ["", "每笔成交都有买有卖，净额只说明哪边更主动；ETF 申购赎回要收盘后才知道。不构成投资建议。"]
    return {"push": False, "push_text": "", "text": "\n".join(lines)}
