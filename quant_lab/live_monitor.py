"""Alpaca 盘中监控（Algo Trader Plus 实时）：大盘均线、场外大单、期权大单。观察用，0 票，不下单。

- 时间窗按固定时点切（10:12 / 12:12 / 14:12 / 16:12），上一时点到这一时点只报一次，不需要保存状态。
- 均线含当前价：前 n−1 个收盘 + 现价；日线为分红拆股复权，和 data/kline 同口径。穿越 = 窗口两端在均线的不同侧。
- 场外 = 交易所代码 D，含暗池和券商内部撮合。红绿是 Lee-Ready 推断，只作参考。
- 期权方向靠盘中录下的买卖价推断（quant_lab/option_sides.py）；没录到的是 ❓，不猜。
"""
from __future__ import annotations

import threading
import time
from concurrent.futures import ThreadPoolExecutor

import pandas as pd
import requests

from quant_lab import alpaca_data as ad
from quant_lab import darkpool_board as db
from quant_lab.dark_quote_label import when_from_ns
from quant_lab import option_flow as of
from quant_lab import option_sides as sides
from quant_lab import sip_sessions as ss

INDEXES = ["SPY", "QQQ", "IWM", "DIA", "SMH"]
OPTIONS = ["SPX", "SPY", "QQQ", "IWM", "MU", "NVDA", "TSLA", "SPCX", "VST", "GOOGL", "META", "MSFT", "AMZN",
           "ANT", "PLTR", "TSM", "AMD", "SMH", "NDX",
           "AAPL", "AVGO", "IBIT", "INTC"]  # 第二行按用户 2026-12-23 样图补
SECTORS = {"XLC": "通信", "XLK": "科技", "SMH": "半导体", "XLE": "能源", "XLI": "工业", "XLRE": "地产", "XLY": "可选消费", "XLU": "公用事业",
           "XLF": "金融", "XLB": "材料", "XLV": "医疗", "XLP": "必需消费"}  # 用户 2026-12-23：这些板块需要关注
SLOTS = ("10:12", "12:12", "14:12", "16:12")
SLOT_VALID = pd.Timedelta(minutes=100)  # 晚到 100 分钟以内仍按这个时点出
MAS = (20, 50, 200)
OPT_MIN = 1_000_000  # 指数 / ETF 期权大单：≥100 万美元（David 2026-12-28 分层门槛）
OPT_MIN_STOCK = 250_000  # 个股期权大单：≥25 万美元
DARK_MIN = 1_000_000  # 美股暗池大单：≥100 万美元，不改
CRYPTO_MIN = 100_000  # 加密货币大单：≥10 万美元，不改
# 旧接口：SPX / NDX 曾单独 ≥200 万。分层后指数 / ETF 一律走 OPT_MIN，这里留空以免旧调用抬高门槛。
OPT_MIN_BY: dict[str, float] = {}
OPT_ITM = 0.05  # 价内超过成交时现价的 5% 不算大单：多是替代持股、套利或换仓；这个口径和用户样图 8 只股票的笔数、总额完全一致
ROOTS = {"SPX": ("SPX", "SPXW"), "NDX": ("NDX", "NDXP")}  # 指数期权的每日 / 每周到期在另一个代码下
OPT_ULTRA = 10_000_000  # 期权表格图的超大单门槛（用户样图）
OPT_UNUSUAL = 10_000_000  # 指数 / ETF 异常大单：≥1000 万（用户 2026-12-29）
OPT_UNUSUAL_STOCK = 1_000_000  # 个股异常大单：≥100 万（用户 2026-12-29）
DARK_UNUSUAL = 10_000_000  # 暗池异常大单：≥1000 万
NIGHT = pd.Timedelta(hours=12, minutes=30)  # 暗池从开盘前 12.5 小时 = 前一晚 21:00 算起
INDEX_PROXY = {"SPX": ("SPY", 10.0), "NDX": ("QQQ", 41.0)}  # 指数没有股票成交，用 ETF 换算；倍数由期权平价算，算不出才用这里的近似
# 指数 / ETF 期权保持 ≥$1M；其余个股降到 ≥$250k。SPCX 按 2026-12-28 批准名单留在指数 / ETF 档。
OPTION_INDEX_ETF = frozenset({
    "SPX", "SPXW", "SPY", "QQQ", "IWM", "SMH", "SPCX", "DIA", "NDX", "NDXP",
    "RUT", "RUTW", "VIX", "VIXW", "XSP", "TLT", "GLD", "SLV", "HYG",
    "XLF", "XLE", "XLK", "XLV", "XLI", "XLY", "XLP", "XLU", "XLB", "XLRE", "XLC",
    "ARKK",
})
_ROOT_ALIAS = {"SPXW": "SPX", "NDXP": "NDX", "RUTW": "RUT", "VIXW": "VIX"}
CRYPTO_SYMBOLS = frozenset({"BTC/USD", "ETH/USD", "BTCUSD", "ETHUSD", "BTC-USD", "ETH-USD"})


def option_underlying(symbol: str) -> str:
    """期权合约、根代码或标的代码 → 标的。SPXW / NDXP 归到 SPX / NDX。"""
    s = str(symbol or "").strip().upper()
    if not s:
        return ""
    matched = of.OCC.match(s)
    if matched:
        s = matched[1]
    return _ROOT_ALIAS.get(s, s)


def option_large_order_threshold(symbol: str) -> float:
    """期权大单金额门槛：指数 / ETF ≥ $1,000,000；个股 ≥ $250,000。"""
    ticker = option_underlying(symbol)
    if ticker in OPTION_INDEX_ETF or ticker in SECTORS or ticker in INDEXES:
        return float(OPT_MIN)
    return float(OPT_MIN_STOCK)


def option_unusual_threshold(symbol: str) -> float:
    """期权异常大单：指数 / ETF ≥ $10,000,000；个股 ≥ $1,000,000。"""
    ticker = option_underlying(symbol)
    if ticker in OPTION_INDEX_ETF or ticker in SECTORS or ticker in INDEXES:
        return float(OPT_UNUSUAL)
    return float(OPT_UNUSUAL_STOCK)


def dark_pool_unusual_threshold(symbol: str | None = None) -> float:
    """暗池异常大单门槛：≥ $10,000,000。"""
    return float(DARK_UNUSUAL)


def dark_pool_large_order_threshold(symbol: str | None = None) -> float:
    """美股暗池大单门槛，保持 ≥ $1,000,000。"""
    return float(DARK_MIN)


def crypto_large_order_threshold(symbol: str | None = None) -> float:
    """加密货币大单门槛，保持 ≥ $100,000。"""
    return float(CRYPTO_MIN)


class RetrySession(requests.Session):
    """订阅刚升级时各服务器生效不齐，会随机返回 403；短暂重试，真没权限仍然报错。"""

    def close(self):
        self._sqrc_closed = True
        super().close()

    def get(self, url, **kw):
        # One HTTP request per call. 403 is a permission result, not a transient miss;
        # retrying it 40 times burned the free-tier 200/min budget.
        r = super().get(url, **kw)
        if r.status_code in {401, 403, 409, 422}:
            try:
                from quant_lab.alpaca_tier import note_http
                note_http(r.status_code, getattr(r, "text", "")[:300])
            except Exception:
                pass
        return r


_LOCAL = threading.local()


def session() -> RetrySession:
    current = getattr(_LOCAL, "s", None)
    if current is None or getattr(current, "_sqrc_closed", False):
        _LOCAL.s = RetrySession()
    return _LOCAL.s


def drop_session(expected=None) -> None:
    """Close the thread-local SIP session so a discarded connection is not left in CloseWait."""
    current = getattr(_LOCAL, "s", None)
    if current is None:
        return
    if expected is not None and current is not expected:
        return
    try:
        current.close()
    except Exception:
        pass
    try:
        delattr(_LOCAL, "s")
    except Exception:
        pass


def window(now: pd.Timestamp, bounds, manual: bool = False) -> dict:
    """{start, end, final, slot}。手动运行或不在时点附近：开盘到现在。"""
    day = now.normalize()
    slots = [day + pd.Timedelta(f"{s}:00") for s in SLOTS]
    done = [i for i, t in enumerate(slots) if t <= now]
    if manual or not done or (now - slots[done[-1]] > SLOT_VALID and done[-1] < len(slots) - 1):
        return {"start": bounds[0], "end": now, "final": now >= slots[-1], "slot": ""}
    i = done[-1]
    if i == len(slots) - 1:  # 收盘总结：全天
        return {"start": bounds[0], "end": now, "final": True, "slot": SLOTS[i]}
    return {"start": slots[i - 1] if i else bounds[0], "end": slots[i], "final": False, "slot": SLOTS[i]}


def ma_view(closes: list[float], price: float, base_price: float | None) -> dict:
    """closes = 截至上一交易日的收盘。base_price = 窗口起点价格；None 表示和上一交易日收盘比。"""
    out = {}
    for n in MAS:
        if len(closes) < n:
            out[n] = {"gap": None, "cross": ""}
            continue
        head = closes[-(n - 1):]
        ma = (sum(head) + price) / n
        if base_price is None:
            before = closes[-1] - sum(closes[-n:]) / n
        else:
            before = base_price - (sum(head) + base_price) / n
        after = price - ma
        out[n] = {"ma": ma, "gap": price / ma - 1, "cross": "上穿" if before <= 0 < after else "跌破" if before >= 0 > after else ""}
    return out


def index_rows(now, bounds, win) -> list[dict]:
    today = now.normalize()
    daily = ad.bars(INDEXES, today - pd.Timedelta(days=330), now, session=session())
    minute = ad.bars(INDEXES, bounds[0], min(win["end"], bounds[1]), timeframe="1Min", session=session())
    rows = []
    for s in INDEXES:
        d, m = daily.get(s, pd.DataFrame()), minute.get(s, pd.DataFrame())
        if d.empty or m.empty:
            rows.append({"ticker": s, "error": "行情未读到"})
            continue
        closes = d.loc[d.index < today, "Close"].tolist()
        m = m[m.index < min(win["end"], bounds[1])]
        prior = m.loc[m.index < win["start"], "Close"]
        if m.empty or not closes:
            rows.append({"ticker": s, "error": "行情未读到"})
            continue
        closed = win["end"] >= bounds[1] and (d.index >= today).any()
        price = float(d["Close"].iloc[-1]) if closed else float(m["Close"].iloc[-1])
        rows.append({"ticker": s, "price": price, "chg": price / closes[-1] - 1,
                     "ma": ma_view(closes, price, float(prior.iloc[-1]) if len(prior) else None)})
    return rows


def sector_state(closes: list[float], spy: list[float]) -> dict:
    """相对 SPY 的 5 日和 20 日超额；closes 最后一个是当前价，两列已按日期对齐。只描述现状，未经检验能预测。"""
    x5, x20 = ((closes[-1] / closes[-1 - n]) - (spy[-1] / spy[-1 - n]) for n in (5, 20))
    return {"x5": x5, "x20": x20, "state": ("领先" if x5 > 0 else "转弱") if x20 > 0 else ("改善" if x5 > 0 else "落后")}


def sector_rows(now, bounds, win) -> list[dict]:
    today, end, names = now.normalize(), min(win["end"], bounds[1]), [*SECTORS, "SPY"]
    daily = ad.bars(names, today - pd.Timedelta(days=60), now, session=session())
    minute = ad.bars(names, bounds[0], end, timeframe="1Min", session=session())
    past = pd.DataFrame({s: d.loc[d.index < today, "Close"] for s, d in daily.items()})
    live = {s: float(m.loc[m.index < end, "Close"].iloc[-1]) for s, m in minute.items() if (m.index < end).any()}
    rows = []
    for s, name in SECTORS.items():
        pair = past[[s, "SPY"]].dropna() if {s, "SPY"} <= set(past) & set(live) else pd.DataFrame()
        if len(pair) < 21:
            rows.append({"ticker": s, "error": "板块未读到"})
            continue
        c, spy = pair[s].tolist(), pair["SPY"].tolist()
        rows.append({"ticker": s, "name": name, "chg": live[s] / c[-1] - 1, "before": sector_state(c, spy)["state"],
                     **sector_state([*c, live[s]], [*spy, live["SPY"]])})
    return rows


def dark_row(symbol: str, bounds, win) -> dict:
    """前一晚 21:00 到窗口终点的场外大单（单笔 ≥ 500 万）汇总；new = 窗口内新出现的超大单（≥ 5000 万）。

    夜盘、盘前、盘中、盘后一起算（用户 2026-12-24：TSLA 盘前 3.55 亿那笔漏了）。big_prints 自带延伸，这里抵消掉。
    """
    s, first = session(), bounds[0] - NIGHT
    found = db.big_prints(symbol, (first + db.PRE_OPEN, win["end"] - db.AFTER_CLOSE), s)
    prints = [p for p in found if not p["void"] and first <= p["time"] < win["end"]]
    tagged = db.tag(prints, bounds[1], lambda t: db.prior_quote(symbol, t, s))
    row = db.summarize(symbol, bounds[0].date(), tagged, [p for p in tagged if p["time"] < bounds[0]])
    since = first if win["start"] <= bounds[0] else win["start"]
    row["prints"] = [[p["time"].strftime("%H:%M:%S"), p["price"], p["notional"], p["ref"], p["special"], p["after"]] for p in tagged]
    row["new"] = [{"ticker": symbol, "time": p["time"].strftime("%H:%M"), "price": p["price"], "notional": p["notional"],
                   "ref": p["ref"], "after": p["after"], "special": p["special"],
                   "when": when_from_ns(int(pd.Timestamp(p["time"]).tz_convert("UTC").value))}
                  for p in tagged if p["notional"] >= db.ULTRA and p["time"] >= since]
    return row


def option_board(ticker: str, trades: list[dict]) -> dict:
    """表格图的一行（列按用户 2026-12-23 样图）：看多 / 看空 / 中间 / 没录到报价。"""
    row = {"ticker": ticker, "trades": len(trades), "calls": sum(t["right"] == "C" for t in trades), "puts": sum(t["right"] == "P" for t in trades),
           "premium": float(sum(t["premium"] for t in trades)), "latest": max((t["clock"] for t in trades), default="")}
    for k in ("bull", "bear", "mid", "unk"):
        mine = [t["premium"] for t in trades if t["side"] == k]
        row[f"{k}_premium"], row[f"{k}_ultra"] = float(sum(mine)), sum(v >= OPT_ULTRA for v in mine)
        row[f"{k}_big"] = len(mine) - row[f"{k}_ultra"]
    return row


def spot_path(proxy: str, bounds, end) -> pd.Series:
    """正股分钟收盘价；判断价内要用成交当时的价格，不能用取数时的价格。"""
    d = ad.bars(proxy, bounds[0], min(end, bounds[1]), timeframe="1Min", adjustment="raw", session=session()).get(proxy, pd.DataFrame())
    return d["Close"] if len(d) else pd.Series(dtype=float)


def spot_at(path: pd.Series, t: pd.Timestamp, default: float) -> float:
    if path.empty:
        return default
    seen = path[path.index < t.floor("min")]
    return float(seen.iloc[-1] if len(seen) else path.iloc[0])


def index_ratio(ticker: str, day: str, etf: float) -> float:
    """指数 ÷ ETF 倍数：最近到期日平值附近，指数 ≈ 行权价 + 看涨中间价 − 看跌中间价。"""
    rough = INDEX_PROXY[ticker][1]
    exp = (pd.Timestamp(day) + pd.Timedelta(days=1), pd.Timestamp(day) + pd.Timedelta(days=7))
    pairs: dict[tuple, dict] = {}
    from quant_lab.alpaca_tier import option_feed
    params = {"feed": option_feed(), "limit": 1000, "expiration_date_gte": str(exp[0].date()), "expiration_date_lte": str(exp[1].date()),
              "strike_price_gte": etf * rough * 0.97, "strike_price_lte": etf * rough * 1.03}
    for root in ROOTS[ticker]:
        for page in ad._paged(f"{of.BASE}/snapshots/{root}", params, "snapshots", session()):
            for sym, snap in (page or {}).items():
                k, q = of.parse(sym), (snap or {}).get("latestQuote") or {}
                if k and 0 < (q.get("bp") or 0) < (q.get("ap") or 0):
                    pairs.setdefault((k["expiration"], k["strike"]), {})[k["right"]] = (q["bp"] + q["ap"]) / 2
    full = {k: v for k, v in pairs.items() if len(v) == 2}
    if not full:
        return rough
    first = min(k[0] for k in full)
    near = sorted((abs(v["C"] - v["P"]), k[1] + v["C"] - v["P"]) for k, v in full.items() if k[0] == first)[:5]
    ratio = sorted(level for _, level in near)[len(near) // 2] / etf
    return ratio if abs(ratio / rough - 1) < 0.05 else rough


def option_row(ticker: str, day: str, win, multi: set[str], void: set[str], bounds, quotes: dict | None = None) -> dict:
    s, delayed = session(), False
    contracts: dict[str, dict] = {}
    for root in ROOTS.get(ticker, (ticker,)):
        try:
            contracts |= of.chain(root, day, s, feed="opra")
        except requests.HTTPError as exc:
            if exc.response is None or exc.response.status_code != 403:
                raise
            contracts, delayed = contracts | of.chain(root, day, s), True
    if not contracts:
        raise ValueError("快照里没有今天的期权成交")
    floor = option_large_order_threshold(ticker)
    hot = [c for c, v in contracts.items() if v["premium"] >= floor]
    full = of.big_trades(hot, (bounds[0], win["end"] - of.LATE), multi, void, s) if hot else []
    proxy, times = INDEX_PROXY.get(ticker, (ticker, 1.0))
    path = spot_path(proxy, bounds, win["end"])
    last = float(path.iloc[-1]) if len(path) else ad._get(f"{ad.BASE}/{proxy}/trades/latest", {"feed": "sip"}, s)["trade"]["p"]
    if ticker in INDEX_PROXY:
        times = index_ratio(ticker, day, last)
    spot = last * times
    kept, raw = [], []
    for t in full:
        at = pd.Timestamp(t["time"]).tz_convert(ad.NY)
        if not bounds[0] <= at < win["end"]:
            continue
        k = of.parse(t["symbol"])
        ns = sides.trade_ns(t["time"])
        t["side"] = sides.direction(k["right"], t["price"], ns, (quotes or {}).get(sides.key(t["symbol"], ns, t["price"], t["size"])))
        t.update(k, time=at.strftime("%H:%M"), clock=at.strftime("%H:%M:%S"), new=bool(at >= win["start"]))
        here = spot_at(path, at, last) * times
        t["deep"] = (1 - k["strike"] / here if k["right"] == "C" else k["strike"] / here - 1) > OPT_ITM
        if t["premium"] >= floor:
            raw.append(t)
            if not t["deep"]:
                kept.append(t)
    board = option_board(ticker, kept)
    trades = sorted((t for t in kept if t["new"]), key=lambda t: -t["premium"])
    by_exp: dict[str, dict] = {}
    for t in trades:
        e = by_exp.setdefault(t["expiration"], {"C": 0.0, "P": 0.0, "multi": 0.0, "n": 0})
        e["multi" if t["multi"] else t["right"]] += t["premium"]
        e["n"] += 1
    big = sorted(raw, key=lambda t: -t["premium"])[:4000]
    return {**of.summarize(ticker, day, contracts, trades), "board": board, "window": option_board(ticker, trades), "by_exp": by_exp,
            "contracts": of.by_contract(ticker, day, trades, contracts, 15), "top_single": [t for t in trades if not t["multi"]][:3],
            "top_multi": [t for t in trades if t["multi"]][:2], "delayed": delayed, "spot": spot,
            "prints": [[t["clock"], t["symbol"], t["price"], t["size"], t["premium"], t["multi"], t.get("codes", ""), t["side"]] for t in big]}


def _each(fn, names: list[str], workers: int = 6) -> tuple[list, list[str]]:
    def run(n):
        try:
            return n, fn(n), ""
        except Exception as exc:  # 单只失败不影响其他，失败写进结果
            return n, None, ss.fetch_error(exc)
    with ThreadPoolExecutor(workers) as ex:
        got = list(ex.map(run, names))
    return [r for _, r, e in got if not e], [f"{n}（{e}）" for n, _, e in got if e]


def collect(now: pd.Timestamp, dark_names: list[str], manual: bool = False) -> dict:
    day = str(now.date())
    bounds = next(iter(ss.session_schedule(day, day).values()), None)
    if bounds is None or bounds[0].date() != now.date() or now <= bounds[0]:
        return {"status": "closed", "day": day}
    win = window(now, bounds, manual)
    failed = []
    try:
        index = index_rows(now, bounds, win)
    except Exception as exc:
        index, failed = [], [f"大盘（{ss.fetch_error(exc)}）"]
    failed += [f"{r['ticker']} 行情" for r in index if r.get("error")]
    try:
        sectors = sector_rows(now, bounds, win)
    except Exception as exc:
        sectors = []
        failed.append(f"板块（{ss.fetch_error(exc)}）")
    failed += [f"{r['ticker']} 板块" for r in sectors if r.get("error")]
    dark, bad = _each(lambda s: dark_row(s, bounds, win), dark_names)
    failed += [f"暗池 {b}" for b in bad]
    try:
        multi, void = of.condition_sets(ad._get(f"{of.BASE}/meta/conditions/trade", {}, session()))
        try:
            seen = sides.load(day)["quotes"]
        except Exception as exc:  # 方向读不到不影响其他，图上全部是 ❓
            seen = {}
            failed.append(f"期权方向（{ss.fetch_error(exc)}）")
        opts, bad = _each(lambda s: option_row(s, day, win, multi, void, bounds, seen), OPTIONS)
        failed += [f"期权 {b}" for b in bad]
    except Exception as exc:
        opts = []
        failed.append(f"期权（{ss.fetch_error(exc)}）")
    return {"status": "ok", "day": day, "start": win["start"].strftime("%H:%M"), "end": win["end"].strftime("%H:%M"),
            "slot": win["slot"], "final": win["final"], "index": [r for r in index if not r.get("error")],
            "sectors": [r for r in sectors if not r.get("error")],
            "dark": sorted((p for row in dark for p in row.pop("new")), key=lambda p: -p["notional"]),
            "board": sorted((row for row in dark if row["trades"]), key=lambda row: -row["trades"]), "options": opts, "failed": failed}


def money(v: float) -> str:
    return "0" if not v else f"{v / 1e8:.2f}亿" if v >= 1e8 else f"{v / 1e4:.0f}万"


def leg(t: dict) -> str:
    exp = f"{int(t['expiration'][5:7])}/{int(t['expiration'][8:])}"
    if t["expiration"][:4] != str(pd.Timestamp.now(tz=ad.NY).year):
        exp = f"{t['expiration'][2:4]}年{exp}"
    return f"{t['time']} {exp} {t['strike']:g}{'看涨' if t['right'] == 'C' else '看跌'} {t['size']:.0f}张 {money(t['premium'])}"


MARKS = {"bull": "🟢", "bear": "🔴", "mid": "⚪", "unk": "❓"}


def side_text(b: dict) -> str:
    return " ".join(f"{m}{money(b[f'{k}_premium'])}" for k, m in MARKS.items() if b[f"{k}_premium"]) or "—"


def render(r: dict) -> dict:
    """手机一屏正文 + 200 字以内推送。push：有新大单、均线穿越或收盘总结。"""
    if r["status"] != "ok":
        return {"push": False, "push_text": "", "text": f"{r['day']} 非交易时段，不推送。"}
    crosses = [f"{x['ticker']} {v['cross']}{n}日线" for x in r["index"] for n, v in x["ma"].items() if v["cross"]]
    opts = sorted((o for o in r["options"] if o["big_trades"]), key=lambda o: -o["big_premium"])
    n_opt, prem = sum(o["big_trades"] for o in opts), sum(o["big_premium"] for o in opts)
    dark_total = sum(p["notional"] for p in r["dark"])
    market = " ".join(f"{x['ticker']}{x['chg']:+.1%}" for x in r["index"][:3]) or "大盘未读到"
    head = "、".join(crosses) if crosses else "大盘没有穿均线" if r["index"] else "大盘未读到"
    summary = f"{head}；暗池超大单 {len(r['dark'])} 笔{' ' + money(dark_total) if r['dark'] else ''}；期权大单 {n_opt} 笔{' ' + money(prem) if n_opt else ''}"
    span = f"{r['start']}–{r['end']}"
    lines = [f"{'收盘总结' if r['final'] else '盘中'}（{r['day'][5:]} {span} ET）", f"结论：{summary}。", "", "【大盘】离 20 / 50 / 200 日线"]
    for x in r["index"]:
        gaps = " / ".join("—" if v["gap"] is None else f"{v['gap']:+.1%}" for v in x["ma"].values())
        cross = "、".join(f"{v['cross']}{n}日线" for n, v in x["ma"].items() if v["cross"])
        lines.append(f"{x['ticker']} {x['price']:.2f} {x['chg']:+.2%}｜{gaps}{'｜⚠️' + cross if cross else ''}")
    if r.get("sectors"):
        day = sorted(r["sectors"], key=lambda x: -x["chg"])
        lead = sorted((x for x in r["sectors"] if x["state"] == "领先"), key=lambda x: -x["x20"])
        moved = [f"{x['name']} {x['before']}→{x['state']}" for x in r["sectors"] if x["before"] != x["state"]]
        lines += ["", "【板块】领先 = 5 日和 20 日都跑赢 SPY",
                  "今天强：" + "、".join(f"{x['name']}{x['chg']:+.1%}" for x in day[:3]),
                  "今天弱：" + "、".join(f"{x['name']}{x['chg']:+.1%}" for x in day[:-4:-1]),
                  "领先：" + ("、".join(f"{x['name']}（20日 {x['x20']:+.1%}）" for x in lead) or "无")]
        if moved:
            lines.append("比昨天收盘有变化：" + "、".join(moved))
    span = "今天" if r["final"] or r["start"] == "09:30" else f"{r['start']} 以来"
    lines += ["", "【暗池】红绿为推断；全表见图"]
    if r["board"]:
        buy, sell = (sum(d[k] for d in r["board"]) for k in ("ref_buy_notional", "ref_sell_notional"))
        lines.append(f"夜盘、盘前到现在单笔 ≥500万：{sum(d['trades'] for d in r['board'])} 笔，买 {money(buy)} / 卖 {money(sell)}")
    if pre := sum(d.get("pre_trades", 0) for d in r["board"]):
        lines.append(f"其中夜盘和盘前 {pre} 笔 {money(sum(d['pre_notional'] for d in r['board']))}")
    lines.append(f"{span}超大单（≥5000万）{len(r['dark'])} 笔{'，最大：' if r['dark'] else ''}")
    for p in r["dark"][:3]:
        mark = {"buy": "🟢", "sell": "🔴"}.get(p["ref"], "⚪")
        note = (f"·{p['when']}" if p.get("when") else "") + ("·特殊成交，颜色不可靠" if p["special"] else "")
        lines.append(f"{mark} {p['ticker']} {p['time']} {money(p['notional'])} @{p['price']:.2f}{note}")
    lines += ["", f"【期权】{span}单笔 ≥100万（SPX、NDX ≥200万），不含价内超过 5% 的。🟢看多 🔴看空是按成交价靠近买价还是卖价推断，⚪中间，❓没录到报价"]
    for o in opts[:5]:
        lines.append(f"{o['ticker']} {o['big_trades']}笔 {money(o['big_premium'])}｜{side_text(o['window'])}")
        lines += [f"  最大单腿 {MARKS[t['side']]} {leg(t)}" for t in o["top_single"][:1]]
    top_multi = max(((o["ticker"], t) for o in opts for t in o["top_multi"][:1]), key=lambda x: x[1]["premium"], default=None)
    if top_multi:
        lines.append(f"最大组合的一腿 {top_multi[0]} {MARKS[top_multi[1]['side']]} {leg(top_multi[1])}")
    if opts[5:]:
        lines.append("其余：" + "、".join(f"{o['ticker']} {o['big_trades']}笔 {money(o['big_premium'])}" for o in opts[5:]))
    quiet = [o["ticker"] for o in r["options"] if not o["big_trades"]]
    if quiet:
        lines.append(f"无大单：{'、'.join(quiet)}")
    late = [o["ticker"] for o in r["options"] if o["delayed"]]
    if late:
        lines.append(f"期权快照晚 15 分钟，最近的大单可能漏：{'、'.join(late)}")
    if r["failed"]:
        lines += ["", "未读到：" + "；".join(r["failed"])]
    lines += ["", "暗池含券商内部撮合；大单可能是对冲或调仓。金额为美元。不构成投资建议。"]
    push = bool(r["final"] or crosses or r["dark"] or n_opt)
    # 推送先写最大的几笔期权（用户 2026-12-23：有期权大单进来要告诉我是哪一笔）
    big = sorted(((o["ticker"], t) for o in opts for t in o["top_single"] + o["top_multi"]), key=lambda x: -x[1]["premium"])
    names, seen = [], set()
    for ticker, t in big:
        if ticker not in seen and len(names) < 3:  # 每只股票只写最大的一笔，免得被 SPX 占满
            seen.add(ticker)
            names.append(f"{MARKS[t['side']]}{ticker} {leg(t).split(' ', 1)[1]}{'·组合' if t['multi'] else ''}")
    parts = [f"{'收盘' if r['final'] else r['end']} 期权大单{n_opt}笔{money(prem) if n_opt else ''}{'：' + '；'.join(names) if names else ''}"]
    parts += crosses[:3] + ([f"暗池超大单{len(r['dark'])}笔{money(dark_total)}"] if r["dark"] else []) + [market]
    if r["failed"]:
        parts.insert(1, f"{len(r['failed'])}项未读到")
    lead = "｜".join(parts)
    return {"push": push, "push_text": lead[:195], "text": "\n".join(lines)}
