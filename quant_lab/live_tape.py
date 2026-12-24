"""盘中大单流水：给电脑窗口用（scripts/live_window.py）。只读行情，不存盘，不下单。

- 只用 REST 轮询，不占用期权实时流；那条连接留给 GitHub 上的录制（option-sides.yml）。
- 期权：单笔 ≥20 万的都取（组合单的小腿要用），同一时刻的几条腿用 option_combo_names 合成一张单；一张单 ≥100 万
  （SPX、NDX ≥200 万）才显示。成交额够大的合约每几秒查一次新成交，新冒出来的合约从开盘补起。
- 方向：热门合约每秒记一次买卖价，用成交之前的那个判断；没记到就是 ❓，不猜。
- 暗池：场外单笔 ≥100 万（用户 2026-12-24），和私库存档同一门槛；颜色是 Lee-Ready 推断，只作参考。美股 2026-12-06 起 23 小时交易：交易日从前一晚 21:00 到当天 20:00，
  期权没有夜盘，晚上显示上一个交易日的。
"""
from __future__ import annotations

import sys
import threading
import time
from collections import defaultdict, deque
from concurrent.futures import ThreadPoolExecutor
from datetime import date
from io import BytesIO

import pandas as pd

from quant_lab import alpaca_data as ad
from quant_lab import darkpool_board as db
from quant_lab import live_monitor as lm
from quant_lab import option_combo_names as cn
from quant_lab import option_flow as of
from quant_lab import option_sides as sides
from quant_lab import sip_sessions as ss

TOP = ["SPY", "QQQ", "IWM", "SMH", "TSLA", "SPCX"]  # 用户 2026-12-23：窗口顶部和“重点”按钮
ULTRA, ULTRA_INDEX = 5_000_000, 10_000_000  # 期权超大单：个股和 ETF / SPX 和 NDX（用户 2026-12-23）
STEP, OVERLAP, WIDE = 3.0, 10, 90  # 每轮间隔；每轮往回多查几秒；每 10 轮多查 90 秒，接住晚到的成交
POLL_TOP = 2000  # 每秒记报价的合约数：今天成交额最大的，和 GitHub 录制同一做法
NIGHT, AFTER = pd.Timedelta(hours=12, minutes=30), pd.Timedelta(hours=4)  # 开盘前 12.5 小时 = 前一晚 21:00；收盘后 4 小时
DARK_BIG = 1_000_000
COLORS = 12  # 每秒最多查几笔暗池的报价来上色，新的先查；不挤占实时查询
PRIOR_NS = 3_000_000_000  # 成交前的报价最多用 3 秒内记下的
WORDS = {"看多": "bull", "看空": "bear", "中间": "mid", "偏买": "bull", "偏卖": "bear"}
SIDES = {"Bullish": "bull", "Bearish": "bear", "Pin at middle": "pin", "Short vol": "pin"}  # pin = 赌停在某个价位（用户 2026-12-24：黄色）
NAMES = {"Call Spread": "看涨价差", "Put Spread": "看跌价差", "Call Ratio Spread": "看涨比例价差", "Put Ratio Spread": "看跌比例价差", "Call Calendar": "看涨日历", "Put Calendar": "看跌日历",
         "Call Diagonal / Roll": "看涨对角或移仓", "Put Diagonal / Roll": "看跌对角或移仓", "Call Butterfly": "看涨蝶式", "Put Butterfly": "看跌蝶式", "Iron Condor": "铁鹰", "Iron Butterfly": "铁蝶",
         "Long Straddle": "买跨式", "Short Straddle": "卖跨式", "Long Strangle": "买宽跨", "Short Strangle": "卖宽跨", "Straddle or Synthetic": "跨式或合成", "Strangle or Risk Reversal": "宽跨或风险反转",
         "Risk Reversal": "风险反转", "Synthetic": "合成股票", "Box (financing)": "箱式，借贷用", "Roll / Straddle Calendar": "跨式移仓", "Combo leg (others not seen)": "组合的一腿，其他没看到",
         "Call + Put (different expiries)": "不同到期的 Call 加 Put", "2x Call same side": "两个 Call 同向", "2x Put same side": "两个 Put 同向"}
WORDS_OF = {"SPLIT": ("拆单", "一张大单拆成几笔，2 秒内成交，当一笔看"), "REPEAT": ("反复", "30 分钟内同方向出现 3 次以上"), "SWEEP": ("扫单", "同时扫多家交易所，急着成交"),
            "FLOOR": ("场内", "交易大厅里谈好的单"), "CROSS": ("对敲", "买卖双方由同一家撮合，价格多半事先谈好"), "AUCTION": ("竞价", "在交易所短暂竞价后成交"),
            "COMPRESSION": ("压缩", "减少持仓用的单，方向意义小"), "STOCK-TIED": ("带股票", "同时买卖股票，多半是对冲，方向不可靠"),
            "0DTE": ("今天到期", ""), "WEEKLY": ("7 天内到期", ""), "SHORT-TERM": ("8–60 天到期", ""), "MID-TERM": ("61–365 天到期", ""), "LEAPS": ("超过一年到期", ""),
            "ATM": ("平价", "行权价离现价 2% 以内"), "ITM": ("价内", "现在就有行权价值"), "OTM": ("价外", "要再走一段才有行权价值"), "DEEP OTM": ("深度价外", "离现价 25% 以上"), "ULTRA": ("超大单", "合计 ≥1000 万美元")}
ROOT_OF = {r: t for t in lm.OPTIONS for r in lm.ROOTS.get(t, (t,))}


def stamp(ns: int) -> str:
    return pd.Timestamp(ns, tz="UTC").tz_convert(ad.NY).strftime("%H:%M:%S.%f")[:-3]


def ultra(kind: str, ticker: str, money: float) -> bool:
    return money >= (db.ULTRA if kind == "dark" else ULTRA_INDEX if ticker in lm.INDEX_PROXY else ULTRA)


def make_order(legs: list[dict]) -> dict | None:
    """同一张单的几笔成交 → 一张单；不够大就返回 None。单腿看它自己；组合看合计，并且不能每条腿都是深度价内。"""
    first, floor = legs[0], lm.OPT_MIN_BY.get(legs[0]["ticker"], lm.OPT_MIN)
    if all(x["deep"] for x in legs) or sum(x["money"] for x in legs) < floor:
        return None
    trades = [{"ticker": x["ticker"], "ns": first["ns"], "time": first["time"], "multi": x["multi"], "symbol": x["symbol"], "size": x["size"],
               "money": x["money"], "side": x["side"], "bid": x["q"][0], "ask": x["q"][1]} for x in legs]
    got = cn.group(trades)[0]
    side = SIDES.get(got["lean"], "combo") if first["multi"] else first["side"]
    quotes = {x["symbol"]: x["q"] for x in legs}
    return got | {"id": min(x["id"] for x in legs), "ns": max(x["ns"] for x in legs), "multi": first["multi"], "side": side, "quotes": quotes,
                  "ultra": any(x["ultra"] for x in legs), "how": next((x["how"] for x in legs if x["how"]), "")}


def label(text: str) -> str:
    """只写中文：SPLIT 5x → 拆单 5 笔。英文和解释在完整单子里。"""
    out = []
    for tag in text.split(" | "):
        key, _, count = tag.partition(" ")
        out.append(f"{WORDS_OF[key][0]}{' ' + count.rstrip('x') + ' 笔' if count else ''}" if key in WORDS_OF else tag)
    return " · ".join(out)


def notes(text: str) -> str:
    """完整单子下面的中文说明，只解释这张单上出现的标注。"""
    first, out = text.split("\n", 1)[0], []
    for tag in first[first.rfind("[") + 1:].rstrip("]").split(" | "):
        key = tag if tag in WORDS_OF else tag.split(" ")[0]
        if key in WORDS_OF:
            word, more = WORDS_OF[key]
            out.append(f"{tag} = {word}{'：' + more if more else ''}")
    return "\n".join([text, "", *out, "BID = 靠近买价，多半主动卖；ASK = 靠近卖价，多半主动买；MID = 中间，分不清", "DTE = 几天到期；BE = 保本价；Day Vol = 当日成交量；Prev OI = 之前的未平仓量"])


def target(o: dict) -> str:
    """赌停在哪里：蝶式是中间那档，卖跨式是那个行权价，卖宽跨是两个行权价之间。"""
    ks = sorted({x["strike"] for x in o["legs"]})
    return f"赌停在 {ks[len(ks) // 2]:g} 附近" if len(ks) != 2 else f"赌停在 {ks[0]:g}–{ks[1]:g} 之间"


def yuan(v: float) -> str:
    return f"{v / 1e4:,.0f} 万" if v >= 1e5 else f"{v:,.0f} 美元"


def order_line(o: dict, today: date) -> str:
    """每张单下面一句大白话（用户 2026-12-24：简单易懂）；细节点开才看。"""
    legs, lean = o["legs"], o["lean"]
    days = min((date.fromisoformat(x["exp"]) - today).days for x in legs)
    when = "今天到期" if days <= 0 else f"{days} 天到期" if days < 365 else f"{days / 365:.1f} 年到期"
    if not o["multi"]:
        x = legs[0]
        call, even = x["right"] == "C", x["strike"] + cn.price(x) * (1 if x["right"] == "C" else -1)
        way = f"{'涨过' if call else '跌破'} {even:,.2f}"
        text = {1: f"买 {'Call' if call else 'Put'}，{way} 才赚", -1: f"卖 {'Call' if call else 'Put'}，不{way} 就赚"}.get(x["act"], "买还是卖，分不清")
        return f"{text} · {when}"
    if o["side"] == "pin":
        return f"{target(o)} · {when}"
    if o["name"] in ("Call Spread", "Put Spread") and lean in ("Bullish", "Bearish"):
        low, high = legs
        call = low["right"] == "C"
        net = abs(cn.price(low) - cn.price(high))
        if 0 < net < high["strike"] - low["strike"]:
            even, paid = low["strike"] + net if call else high["strike"] - net, (lean == "Bullish") == call
            way = f"{'涨过' if call else '跌破'} {even:,.2f}"
            return f"{'付' if paid else '收'} {yuan(net * o['size'] * 100)}，{way + ' 才赚' if paid else '不' + way + ' 就赚'} · {when}"
    word = {"Bullish": "整张偏多", "Bearish": "整张偏空", "Neutral": "不赌涨跌", "Long vol": "赌大涨或大跌", "Away from middle": "赌大涨或大跌"}.get(lean, "分不清")
    return f"{word}{'（估算）' if o.get('tilt') else ''} · {when}"


def known_acts(o: dict) -> list[int] | None:
    """每条腿买 1 / 卖 -1；价差和蝶式按整张的判断补齐。有一条分不清 → None。"""
    lean, name, n = o["lean"], o["name"], len(o["legs"])
    if name in ("Call Spread", "Put Spread") and lean in ("Bullish", "Bearish"):
        return [1, -1] if lean == "Bullish" else [-1, 1]
    if n == 3 and lean in ("Pin at middle", "Away from middle"):
        return [1, -1, 1] if lean == "Pin at middle" else [-1, 1, -1]
    acts = [x["act"] for x in o["legs"]]
    return acts if all(acts) else None


def payoff(o: dict, spot: float | None) -> dict | None:
    """到期时的盈亏：折线的转折点和四个数。分不清买卖、或到期日不同 → None。"""
    acts, legs = known_acts(o), o["legs"]
    if not acts or len({x["exp"] for x in legs}) > 1:
        return None

    def at(price: float) -> float:
        return sum(a * x["size"] * 100 * (max((price - x["strike"]) * (1 if x["right"] == "C" else -1), 0) - cn.price(x)) for a, x in zip(acts, legs, strict=True))
    ks = sorted({x["strike"] for x in legs})
    seen = [*ks, spot] if spot else ks
    room = max((max(seen) - min(seen)) * 0.3, max(seen) * 0.03)
    far = ks[-1] * 3
    corner, up, down = [0.0, *ks, far], at(far + 1) - at(far), at(0) - at(1)
    even = [a + (b - a) * at(a) / (at(a) - at(b)) for a, b in zip(corner, corner[1:]) if at(a) * at(b) < 0]
    if len(ks) == 1 or not even:  # 单腿的保本可能在很远的地方，也要画得到
        room = max(room, *(abs(e - k) * 1.4 for e in even for k in ks)) if even else room
    low, high = max(min([*seen, *even]) - room * 0.6, 0.0), max([*seen, *even]) + room * 0.6
    net = -sum(a * x["money"] for a, x in zip(acts, legs, strict=True))
    best, worst = max(map(at, corner)), min(map(at, corner))
    win = "涨越多赚越多" if up > 1e-6 else "跌越多赚越多" if down > 1e-6 and best == at(0) else yuan(max(best, 0))
    lose = "无上限" if up < -1e-6 else "跌越多亏越多" if down < -1e-6 and worst == at(0) else yuan(max(-worst, 0))
    return {"points": [[p, at(p)] for p in [low, *(k for k in ks if low < k < high), high]],
            "stats": [["净收" if net > 0 else "净付", yuan(abs(net))], ["保本", " / ".join(f"{e:,.2f}" for e in even) or "没有"], ["最多赚", win], ["最多亏", lose]]}


def dark_spot(r: dict) -> str:
    """成交在买卖价的哪里。"""
    bid, ask = r.get("q") or (None, None)
    if not (bid and ask and bid < ask):
        return ""
    at = (r["price"] - bid) / (ask - bid)
    return "高过卖价" if at > 1.001 else "低过买价" if at < -0.001 else "靠近卖价" if at > 0.6 else "靠近买价" if at < 0.4 else "中间"


def dark_line(r: dict) -> str:
    where = dark_spot(r)
    return f"{r['size']:,.0f} 股" + (f" · {where}" if where else "")


def slim_order(o: dict) -> dict:
    """传给页面的一张单。"""
    return {"id": o["id"], "time": o["time"], "ticker": o["ticker"], "name": NAMES.get(o["name"]) or f"{len(o['legs'])} 腿组合", "lean": o["lean"], "side": o["side"], "multi": o["multi"], "money": o["money"],
            "ultra": o["ultra"], "tag": " · ".join(label(x) for x in (o["how"], o.get("repeat")) if x),
            "legs": [{"exp": x["exp"], "strike": x["strike"], "right": x["right"], "size": x["size"], "dot": cn.dot(x)} for x in o["legs"]]}


def slim_dark(r: dict) -> dict:
    return {k: r[k] for k in ("id", "time", "ticker", "price", "size", "money", "when", "side", "ultra")} | {"line": dark_line(r)}


class Book:
    """去重后的大单。同一毫秒同价同量的几笔算几笔：每次查询里数到几笔，就取历次的最大值。"""

    def __init__(self):
        self.rows, self.lock, self.seq = {}, threading.Lock(), 0
        self.changed = 0  # 有新单或改了方向就加一，用来决定要不要重新合成

    def add(self, found: list[tuple[tuple, dict]]) -> list[dict]:
        count, fresh = defaultdict(int), []
        with self.lock:
            for key, row in found:
                count[key] += 1
                full = (*key, count[key])
                if full not in self.rows:
                    self.seq += 1
                    self.rows[full] = {**row, "id": self.seq}
                    fresh.append(self.rows[full])
            self.changed += bool(fresh)
        return fresh

    def drop(self, key: tuple) -> None:
        with self.lock:
            for full in [k for k in self.rows if k[:-1] == key]:
                del self.rows[full]

    def all(self) -> list[dict]:
        with self.lock:
            return sorted(self.rows.values(), key=lambda r: (-r["ns"], -r["id"]))


class Tape:
    def __init__(self, dark_names: list[str]):
        self.dark_names = dark_names
        self.multi, self.void = set(), set()
        self.how: dict[str, str] = {}  # 条件码 → 怎么成交的
        self.index: list[dict] = []
        self.ok: dict[str, float] = {}  # 每个环节最近一次成功的时间
        self.err: dict[str, str] = {}
        self.archive = self.snapshots = None  # 读私库存档、读 GitHub 盘中录制；由 live_window 提供，没有也能用
        self.reset_stock(None, None)
        self.reset_option(None, None)

    def reset_stock(self, day: str | None, bounds) -> None:
        self.day, self.bounds, self.dark, self.dark_done = day, bounds, Book(), set()
        self.dark_sync: str | None = None
        self.colorless: list[dict] = []  # 还没查报价的暗池单

    def reset_option(self, day: str | None, bounds) -> None:
        self.opt_day, self.opt_bounds, self.options = day, bounds, Book()
        self.option_sync: str | None = None
        self.known: dict[str, float] = {}  # 已经从开盘补过的合约
        self.quotes: dict[str, deque] = defaultdict(lambda: deque(maxlen=90))
        self.recorded: dict[str, list] = {}
        self.paths: dict[str, pd.Series] = {}
        self.ratio: dict[str, float] = {}
        self.premium: dict[str, float] = {}
        self.traded: dict[str, dict[str, float]] = {}  # 今天有成交的全部合约，提前记它们的报价
        self.volume: dict[str, float] = {}
        self.oi: dict[str, float] = {}
        self.orders, self.tickets, self.made, self.cache = [], {}, (-1, 0.0), {}
        self.market_ns = 0
        self.lag: deque = deque(maxlen=200)

    # ---------- 期权 ----------
    def scan_chain(self, root: str) -> None:
        got = of.chain(root, self.opt_day, lm.session(), feed="opra")
        self.traded[root] = {c: v["premium"] for c, v in got.items()}
        self.volume |= {c: v["volume"] for c, v in got.items()}
        self.premium |= {c: v["premium"] for c, v in got.items() if v["premium"] >= of.BIG}

    def judge(self, row: dict) -> None:
        """定方向，记下用的买卖价；GitHub 录到的优先，其次窗口自己记的。判不出就保持原样。"""
        q = self.quote(row["symbol"], row["ns"], row["price"], row["size"])
        if q and (side := sides.direction(row["right"], row["price"], row["ns"], q)) != "unk":
            row["side"], row["q"] = side, [q[0], q[1]]

    def quote(self, symbol: str, ns: int, price: float, size: float) -> list | None:
        prior = after = None
        for row, got in reversed(list(self.quotes.get(symbol, ()))):
            if row[2] > ns:
                after = row  # 没有成交前的，就用成交后 1.5 秒内最早的（sides.direction 会检查）
            else:
                prior = row if got >= ns - PRIOR_NS else None
                break
        return self.recorded.get(sides.key(symbol, ns, price, size)) or prior or after

    def option_trade(self, t: dict) -> tuple[tuple, dict] | None:
        """一笔原始成交 （≥20 万）→ 一行；deep = 深度价内。"""
        k, ns = of.parse(t["symbol"]), sides.trade_ns(t["time"])
        ticker = ROOT_OF[of.OCC.match(t["symbol"])[1]]
        if t["premium"] < of.BIG:
            return None
        at = pd.Timestamp(t["time"]).tz_convert(ad.NY)
        proxy, _ = lm.INDEX_PROXY.get(ticker, (ticker, 1.0))
        path, deep = self.paths.get(proxy, pd.Series(dtype=float)), False
        if len(path) and (ticker not in lm.INDEX_PROXY or ticker in self.ratio):
            here = lm.spot_at(path, at, float(path.iloc[-1])) * self.ratio.get(ticker, 1.0)
            deep = (1 - k["strike"] / here if k["right"] == "C" else k["strike"] / here - 1) > lm.OPT_ITM
        row = {
            "ns": ns, "time": at.strftime("%H:%M:%S"), "ticker": ticker, "right": k["right"], "strike": k["strike"], "exp": k["expiration"],
            "price": t["price"], "size": t["size"], "money": t["premium"], "multi": t["multi"], "symbol": t["symbol"],
            "side": "unk", "q": [None, None], "deep": deep, "how": t.get("how") or cn.how(" ".join(self.how.get(c, "") for c in t.get("codes", ""))),
            "ultra": ultra("option", ticker, t["premium"])}
        self.judge(row)
        return (t["symbol"], ns, t["price"], t["size"]), row

    def fetch_options(self, symbols: list[str], start: pd.Timestamp, live: bool) -> None:
        end = min(pd.Timestamp.now(tz=ad.NY) + pd.Timedelta(seconds=30), self.opt_bounds[1] + of.LATE)
        if start >= end:
            return
        found = [r for t in of.big_trades(symbols, (start, end - of.LATE), self.multi, self.void, lm.session()) if (r := self.option_trade(t))]
        fresh = self.options.add(found)
        # 冷门合约第一次出大单，之前没记过报价：马上取最新报价。报价时间早于成交，就是成交时有效的那个
        cold = [r for r in fresh if r["side"] == "unk" and time.time_ns() - r["ns"] < 60_000_000_000]
        if cold and self.option_live():
            names = list(dict.fromkeys(r["symbol"] for r in cold))
            for i in range(0, len(names), 100):
                self.snap(names[i:i + 100])
            for r in cold:
                self.judge(r)
            self.options.changed += 1
        if live:
            self.lag.extend((time.time_ns() - r["ns"]) / 1e9 for r in fresh if r["money"] >= lm.OPT_MIN)

    def poll_options(self, ex, back: int) -> None:
        start = max(self.opt_bounds[0], pd.Timestamp.now(tz=ad.NY) - pd.Timedelta(seconds=back))
        ready = [c for c in self.premium if c in self.known]
        new = [c for c in self.premium if c not in self.known]
        list(ex.map(lambda x: self.fetch_options(x, start, True), [ready[i:i + 100] for i in range(0, len(ready), 100)]))

        def backfill(part):
            self.fetch_options(part, self.opt_bounds[0], False)
            self.known.update(dict.fromkeys(part, time.time()))
        list(ex.map(backfill, [new[i:i + 100] for i in range(0, len(new), 100)]))

    def combine(self) -> None:
        """把成交合成一张张单子：组合按同一标的、同一毫秒合并。只重算有变化的。"""
        if self.made[0] == self.options.changed or time.time() - self.made[1] < 1:
            return
        self.made = (self.options.changed, time.time())
        groups: dict[tuple, list[dict]] = defaultdict(list)
        for r in self.options.all():
            groups[(r["ticker"], r["ns"] // 1_000_000) if r["multi"] else (r["id"],)].append(r)
        cache, out = {}, []
        for k, legs in groups.items():
            mark = tuple((x["id"], x["side"], x["deep"], x["q"][0]) for x in legs)
            old = self.cache.get(k)
            cache[k] = old if old and old[0] == mark else (mark, self.lean(make_order(legs)))
            if cache[k][1]:
                out.append(cache[k][1])
        for o in out:
            o.pop("repeat", None)
        cn.mark_repeats(out)
        self.cache, self.orders, self.tickets = cache, sorted(out, key=lambda o: (-o["ns"], -o["id"])), {o["id"]: o for o in out}

    def context(self, o: dict) -> tuple:
        """这张单当时的现价、日期和每条腿的资料。"""
        proxy, _ = lm.INDEX_PROXY.get(o["ticker"], (o["ticker"], 1.0))
        path, spot = self.paths.get(proxy), None
        if path is not None and len(path) and (o["ticker"] not in lm.INDEX_PROXY or o["ticker"] in self.ratio):
            spot = lm.spot_at(path, pd.Timestamp(o["ns"], tz="UTC").tz_convert(ad.NY), float(path.iloc[-1])) * self.ratio.get(o["ticker"], 1.0)
        info = {x["symbol"]: {"bid": o["quotes"][x["symbol"]][0], "ask": o["quotes"][x["symbol"]][1], "volume": self.volume.get(x["symbol"]), "oi": self.oi.get(x["symbol"])} for x in o["legs"]}
        return spot, date.fromisoformat(self.opt_day), info

    def card(self, number: int) -> dict:
        """点开一张单显示的卡片（用户 2026-12-24 定的模版）。"""
        o = self.tickets.get(number)
        if not o:
            return {"error": "这张单已经更新，请再点一次。"}
        spot, today, _ = self.context(o)
        acts, single = known_acts(o), not o["multi"]
        badge = {"bull": "🟢 偏多", "bear": "🔴 偏空", "pin": "🟡 " + target(o) if o["side"] == "pin" else "", "mid": "⚪ 中间价，分不清"}.get(o["side"], "❓ 分不清")
        tip = "买卖按成交价推断；也可能是平仓或对冲"
        if "STOCK-TIED" in o["how"]:
            tip = "同时买卖股票的单，多半是对冲，方向不可靠"
        elif o["name"] == "Risk Reversal" and o["side"] == "bear":
            tip = "这种单多半是给手上股票买保险，不一定看跌"
        elif o["name"].startswith("Box"):
            tip = "箱式是借钱或放贷，跟涨跌无关"
        elif "Roll" in o["name"] or "Calendar" in o["name"]:
            tip = "多半是移仓，把旧的换到新的到期日"
        elif o.get("tilt"):
            tip = "方向是估算：看股价上涨时整张单赚还是亏"
        elif o["multi"] and not acts:
            tip = "有的腿成交在中间价，看不出是买还是卖，所以不画盈亏"
        return {"ticker": o["ticker"], "name": o["name"], "word": "" if single else NAMES.get(o["name"], ""), "badge": badge, "side": o["side"], "say": order_line(o, today), "spot": spot,
                "payoff": payoff(o, spot), "strikes": sorted({x["strike"] for x in o["legs"]}), "tip": tip, "foot": " · ".join(x for x in (o["time"], label(o["how"]) if o["how"] else "", label(o["repeat"]) if o.get("repeat") else "", f"各腿金额相加 {yuan(o['money'])}" if o["multi"] else f"金额 {yuan(o['money'])}") if x),
                "legs": [{"act": {1: "买", -1: "卖"}.get(acts[i] if acts else x["act"], "?"), "size": x["size"], "exp": f"{int(x['exp'][5:7])}/{int(x['exp'][8:])}/{x['exp'][2:4]}", "what": f"{x['strike']:g} {'Call' if x['right'] == 'C' else 'Put'}",
                          "price": round(cn.price(x), 2), "at": x["at"] or "—", "dot": cn.dot(x)} for i, x in enumerate(o["legs"])],
                "full": self.ticket(number)}

    def lean(self, o: dict | None) -> dict | None:
        """名称判不出方向的组合，再看整张对股价涨跌的敏感度。"""
        if o and o["multi"] and (got := cn.tilt(o, *self.context(o)[:2])):
            o |= {"lean": got, "tilt": True, "side": SIDES.get(got, "combo")}
        return o

    def ticket(self, number: int) -> str:
        """点开一张单看到的完整内容。"""
        o = self.tickets.get(number)
        if not o:
            return "这张单已经更新，请再点一次。"
        return notes(cn.ticket(o, *self.context(o))) + ("\n整张的方向是估算：看股价上涨时这张单赚还是亏。也可能是平仓或移仓。" if o.get("tilt") else "")

    def line(self, o: dict) -> str:
        """列表里的一行重点。"""
        if "line" not in o:
            o["line"] = order_line(o, date.fromisoformat(self.opt_day))
        return o["line"]

    def dark_ticket(self, number: int) -> str:
        """点开一笔暗池：这笔的资料，加上同一价位今天累计多少。"""
        rows = self.dark.all()
        r = next((x for x in rows if x["id"] == number), None)
        if not r:
            return "这一笔已经更新，请再点一次。"
        mine = [x for x in rows if x["ticker"] == r["ticker"]]
        near = [x for x in mine if abs(x["price"] / r["price"] - 1) <= 0.001]
        total = lambda rows, side: sum(x["money"] for x in rows if x["side"] == side) / 1e6  # noqa: E731
        q, when = r.get("q") or (None, None), r["when"] or "盘中"
        lines = [f"{r['ticker']} 场外大单 ${r['money'] / 1e6:,.2f}M [{when}{' | 超大单' if r['ultra'] else ''}]", f"时间 {stamp(r['ns'])} ET", f"{r['size']:,.0f} 股 @{r['price']:,.4f}".rstrip("0").rstrip(".")]
        if where := dark_spot(r):
            lines.append(f"当时买价 {q[0]:,.2f} / 卖价 {q[1]:,.2f}，成交{'在中间' if where == '中间' else where}")
        lines += [f"同一价位（{r['price'] * 0.999:,.2f}–{r['price'] * 1.001:,.2f}）今天 {len(near)} 笔 ${sum(x['money'] for x in near) / 1e6:,.1f}M：偏买 {total(near, 'bull'):,.1f}M / 偏卖 {total(near, 'bear'):,.1f}M",
                  f"{r['ticker']} 今天合计 {len(mine)} 笔 ${sum(x['money'] for x in mine) / 1e6:,.1f}M，这笔排第 {1 + sum(x['money'] > r['money'] for x in mine)}"]
        return "\n".join(lines + ["偏买偏卖是推断；收盘后按收盘价成交的，颜色不可靠。"])

    def snap(self, symbols: list[str]) -> None:
        r = lm.session().get(f"{of.BASE}/quotes/latest", params={"symbols": ",".join(symbols), "feed": "opra"}, headers=ad._headers(), timeout=5)
        r.raise_for_status()
        got = {c: [q["bp"], q["ap"], sides.trade_ns(q["t"])] for c, q in r.json()["quotes"].items()}
        # 用行情自己的时间，不用电脑时钟：电脑慢几秒也不会判错
        self.market_ns = max([self.market_ns, *(q[2] for q in got.values())])
        for c, q in got.items():
            self.quotes[c].append((q, self.market_ns))

    # ---------- 暗池 ----------
    def dark_trades(self, symbols: list[str], start: pd.Timestamp, end: pd.Timestamp) -> None:
        params = {"symbols": ",".join(symbols), "start": ad._iso(start), "end": ad._iso(end), "limit": 10000, "feed": "sip"}
        last, prev, found = {}, {}, []
        for page in ad._paged(f"{ad.BASE}/trades", params, "trades", lm.session()):
            for s, rows in (page or {}).items():
                for r in rows:
                    if s in last and r["p"] != last[s]:
                        prev[s] = last[s]
                    last[s] = r["p"]
                    if r.get("x") != ad.OFF_EXCHANGE or r["p"] * r["s"] < DARK_BIG:
                        continue
                    t = pd.Timestamp(r["t"]).tz_convert(ad.NY)
                    night = t < self.bounds[0] - db.PRE_OPEN
                    key = (s, sides.trade_ns(r["t"]), float(r["p"]), float(r["s"]))
                    if r.get("u") in db.VOID:
                        self.dark.drop(key)
                        continue
                    found.append((key, {"ns": key[1], "time": t.strftime("%H:%M:%S"), "ticker": s, "price": key[2], "size": key[3], "money": key[2] * key[3],
                                        "when": "夜盘" if night else "盘前" if t < self.bounds[0] else "盘后" if t >= self.bounds[1] else "", "side": "unk", "at": t,
                                        "prev": prev.get(s), "ultra": ultra("dark", s, key[2] * key[3])}))
        self.colorless += self.dark.add(found)

    def color_dark(self, ex) -> None:
        """给暗池单查成交前的报价来上色，新的先查。私库对过账的已经有颜色。"""
        waiting = sorted((r for r in self.colorless if r["side"] == "unk"), key=lambda r: -r["ns"])
        now, later = waiting[:COLORS], waiting[COLORS:]

        def one(row):
            q = db.prior_quote(row["ticker"], row["at"], lm.session())
            row["q"] = (q["bp"], q["ap"]) if q else None
            ref = db.ref_side(row["price"], q, row["prev"])
            row["side"] = {"buy": "bull", "sell": "bear"}.get(ref, "unk")
        known = set(map(id, waiting))
        list(ex.map(one, now))
        self.colorless = later + [r for r in self.colorless if r["side"] == "unk" and id(r) not in known]

    def poll_dark(self, back: int) -> None:
        now, end = pd.Timestamp.now(tz=ad.NY), self.bounds[1] + AFTER
        start = max(self.bounds[0] - NIGHT, now - pd.Timedelta(seconds=back))
        if start < end:
            self.dark_trades(self.dark_names, start, min(now + pd.Timedelta(seconds=30), end))

    def backfill_dark(self, symbol: str) -> None:
        self.dark_trades([symbol], self.bounds[0] - NIGHT, min(pd.Timestamp.now(tz=ad.NY), self.bounds[1] + AFTER))
        self.dark_done.add(symbol)

    # ---------- 和存档对账 ----------
    def reconcile(self, kind: str) -> None:
        """收盘后私库有了当天存档：方向以存档为准，窗口缺的补上。盘中先用 GitHub 录到的报价。"""
        book, day = (self.options, self.opt_day) if kind == "option" else (self.dark, self.day)
        raw = self.archive("option_trades" if kind == "option" else "darkpool_trades", day) if self.archive else None
        if raw is None:
            return
        d, mine = pd.read_csv(BytesIO(raw)), defaultdict(list)
        for r in book.all():
            mine[(r.get("symbol", r["ticker"]), stamp(r["ns"]), r["price"], int(r["size"]))].append(r)
        rows, added = 0, 0
        for x in d.to_dict("records"):
            at = pd.Timestamp(f"{day} {x['时间']}", tz=ad.NY)
            if kind == "option":
                if x["代码"] not in lm.OPTIONS:
                    continue
                got = self.option_trade({"symbol": x["合约"], "premium": float(x["成交额"]), "size": x["张数"], "price": float(x["价格"]), "multi": x["组合单"] == "是", "time": at.isoformat(),
                                         "how": x["成交方式"] if isinstance(x.get("成交方式"), str) else ""})
                key = (x["合约"], x["时间"], float(x["价格"]), int(x["张数"]))
            else:
                night = x["时段"] == "夜盘"
                if night:  # 夜盘从前一晚（可能隔着周末）算起
                    start = self.bounds[0] - NIGHT
                    at = pd.Timestamp(f"{start.date()} {x['时间']}", tz=ad.NY)
                    at += pd.Timedelta(days=1) if at < start else pd.Timedelta(0)
                money = float(x["价格"]) * float(x["股数"])
                if x["代码"] not in self.dark_names or x["作废"] == "是" or money < DARK_BIG:
                    continue
                ns = sides.trade_ns(at)
                key = (x["代码"], x["时间"], float(x["价格"]), int(x["股数"]))
                got = (x["代码"], ns, float(x["价格"]), float(x["股数"])), {
                    "ns": ns, "time": x["时间"][:8], "ticker": x["代码"], "price": float(x["价格"]), "size": float(x["股数"]), "money": money,
                    "when": "" if x["时段"] == "盘中" else x["时段"], "side": "unk", "ultra": ultra("dark", x["代码"], money)}
            if got is None:
                continue
            rows += 1
            if mine[key]:
                row = mine[key].pop()
            else:
                fresh = book.add([got])
                added += len(fresh)
                row = fresh[0] if fresh else got[1]
            if verdict := WORDS.get(x["推断方向"]):
                row["side"] = verdict
            if pd.notna(x["买价"]) and pd.notna(x["卖价"]):
                row["q"] = [float(x["买价"]), float(x["卖价"])]
            if kind == "option":
                row["how"] = row["how"] or got[1]["how"]
        book.changed += 1
        extra = sum(map(len, mine.values()))
        text = f"和私库一致 {rows} 笔{f'（刚补 {added} 笔）' if added else ''}" if not extra else f"私库 {rows} 笔，窗口多 {extra} 笔"
        if kind == "option":
            self.option_sync = text
        else:
            self.dark_sync = text

    def sync(self) -> None:
        self.reconcile("option")
        self.reconcile("dark")
        if not self.oi and self.archive and (raw := self.archive("option_oi", "history")):
            h = pd.read_csv(BytesIO(raw))
            h = h[(h["OI日期"] < self.opt_day) & (h["OI日期"] >= str((pd.Timestamp(self.opt_day) - pd.Timedelta(days=6)).date()))]
            self.oi = h.sort_values("OI日期").groupby("合约")["OI"].last().to_dict()

    def use_recorded(self) -> None:
        """盘中：GitHub 录到的方向和 Discord、私库用的是同一份，有就以它为准。"""
        self.recorded = (self.snapshots or sides.load)(self.opt_day)["quotes"] if not self.option_sync else self.recorded
        for r in self.options.all():
            if sides.key(r["symbol"], r["ns"], r["price"], r["size"]) in self.recorded:
                self.judge(r)
        self.options.changed += 1

    # ---------- 大盘和现价 ----------
    def refresh_index(self) -> None:
        got = ad._get(f"{ad.BASE}/snapshots", {"symbols": ",".join(TOP), "feed": "sip"}, lm.session())
        rows = []
        for s in TOP:
            x = got.get(s) or {}
            bar, before = x.get("dailyBar") or {}, x.get("prevDailyBar") or {}
            if not bar or not before:
                continue
            # 夜盘和盘前：日线还是上一个交易日的，就和它的收盘比
            old = str(pd.Timestamp(bar["t"]).tz_convert(ad.NY).date()) < self.day
            price = ((x.get("latestTrade") or {}).get("p") if self.active() else None) or bar["c"]
            rows.append({"ticker": s, "price": price, "chg": price / (bar if old else before)["c"] - 1})
        self.index = rows

    def refresh_paths(self) -> None:
        names = list(dict.fromkeys(lm.INDEX_PROXY.get(t, (t, 1))[0] for t in lm.OPTIONS))
        end = min(pd.Timestamp.now(tz=ad.NY), self.opt_bounds[1])
        if end <= self.opt_bounds[0]:
            return
        got = ad.bars(names, self.opt_bounds[0], end, timeframe="1Min", adjustment="raw", session=lm.session())
        self.paths |= {s: d["Close"] for s, d in got.items() if len(d)}
        for t, (proxy, _) in lm.INDEX_PROXY.items():
            if t not in self.ratio and proxy in self.paths:
                self.ratio[t] = lm.index_ratio(t, self.opt_day, float(self.paths[proxy].iloc[-1]))

    # ---------- 运行 ----------
    def guard(self, name: str, fn, *args) -> bool:
        try:
            fn(*args)
        except Exception as exc:  # 一个环节失败，保留旧数据，下一轮再试
            word = ss.fetch_error(exc)
            if self.err.get(name) != word:
                print(f"{pd.Timestamp.now(tz=ad.NY):%m-%d %H:%M} {name}：{word}", file=sys.stderr, flush=True)
            self.err[name] = word
            return False
        self.ok[name] = time.time()
        self.err.pop(name, None)
        return True

    def session_days(self, now: pd.Timestamp):
        """(股票交易日, 期权交易日)，各为 (日期, 开收盘)。股票前一晚 21:00 就换到下一个交易日，期权要到开盘才换。"""
        plan = ss.session_schedule(now - pd.Timedelta(days=10), now + pd.Timedelta(days=4))
        stock = max(d for d, b in plan.items() if b[0] - NIGHT <= now)
        option = max(d for d, b in plan.items() if b[0] <= now)
        return (str(stock.date()), plan[stock]), (str(option.date()), plan[option])

    def prepare(self) -> None:
        stock, option = self.session_days(pd.Timestamp.now(tz=ad.NY))
        if stock[0] != self.day:
            self.reset_stock(*stock)
        if option[0] != self.opt_day:
            self.reset_option(*option)
        if not self.multi:
            self.how = {k: str(v) for k, v in ad._get(f"{of.BASE}/meta/conditions/trade", {}, lm.session()).items()}
            self.multi, self.void = of.condition_sets(self.how)

    def active(self) -> bool:
        """股票在交易（含夜盘、盘前、盘后）。"""
        return bool(self.bounds) and self.bounds[0] - NIGHT <= pd.Timestamp.now(tz=ad.NY) < self.bounds[1] + AFTER + pd.Timedelta(minutes=1)

    def option_live(self) -> bool:
        return bool(self.opt_bounds) and pd.Timestamp.now(tz=ad.NY) < self.opt_bounds[1] + of.LATE + pd.Timedelta(minutes=2)

    def start(self, stop: threading.Event) -> None:
        ready = threading.Event()

        def loop(name, every, fn, idle=60.0):
            def run():
                ready.wait()
                n = 0
                while not stop.is_set():
                    t0 = time.time()
                    self.guard(name, fn, n)
                    n += 1
                    gap = every if self.active() or name in self.err else idle
                    stop.wait(max(0.1, gap - (time.time() - t0)))
            threading.Thread(target=run, daemon=True).start()

        pools = {k: ThreadPoolExecutor(v) for k, v in {"opt": 10, "quote": 8, "chain": 4, "dark": 4, "color": 6}.items()}
        chain_day = [None]  # 收盘后名单完整读过一次就不再读

        def prepare(n):
            self.prepare()
            ready.set()

        def chains(n):
            live, day = self.option_live(), self.opt_day
            if live or chain_day[0] != day:
                list(pools["chain"].map(self.scan_chain, list(ROOT_OF)))
                chain_day[0] = None if live else day

        def options(n):
            if self.paths:
                self.poll_options(pools["opt"], WIDE if n % 10 == 0 else OVERLAP)

        def quotes(n):
            if self.option_live():
                money = {c: v for part in list(self.traded.values()) for c, v in part.items()}
                top = sorted(money, key=money.get, reverse=True)[:POLL_TOP]
                list(pools["quote"].map(self.snap, [top[i:i + 100] for i in range(0, len(top), 100)]))

        def dark(n):
            self.poll_dark(WIDE if n % 10 == 0 else OVERLAP)

        def history(n):
            todo = [s for s in self.dark_names if s not in self.dark_done]
            list(pools["dark"].map(self.backfill_dark, todo))

        def recorded(n):
            if not self.option_sync:
                self.use_recorded()

        def archived(n):
            if self.options.rows or self.dark.rows:
                self.sync()

        def first():
            while not stop.is_set() and not self.guard("准备", prepare, 0):
                stop.wait(5)
        threading.Thread(target=first, daemon=True).start()
        loop("准备", 20, prepare, 20)
        loop("大盘", STEP, lambda n: self.refresh_index())
        loop("现价", 60, lambda n: self.refresh_paths() if self.option_live() or not self.paths else None)
        loop("合约名单", 15, chains, 600)
        loop("期权", STEP, options, 30)
        loop("报价", 1, quotes)
        loop("暗池", STEP, dark, 600)
        loop("暗池补数", 60, history)
        loop("暗池颜色", 1, lambda n: self.color_dark(pools["color"]))
        loop("方向补录", 300, recorded, 1800)
        loop("私库对账", 600, archived, 600)

    def state(self) -> dict:
        self.combine()
        now, dark = pd.Timestamp.now(tz=ad.NY), self.dark.all()

        def total(rows):
            out: dict[str, dict] = {}
            for r in rows:
                b = out.setdefault(r["ticker"], {"ticker": r["ticker"], "n": 0, "money": 0.0, "bull": 0.0, "bear": 0.0, "unk": 0.0, "mid": 0.0, "combo": 0.0, "ultra": 0})
                b["n"] += 1
                b["money"] += r["money"]
                b["combo" if r.get("multi") else r["side"]] += r["money"]  # 组合的金额是各腿相加，不算进多空
                b["ultra"] += r["ultra"]
            return sorted(out.values(), key=lambda b: -b["money"])

        def recent(rows, slim):  # 最新 300 笔，加上全天所有超大单
            return [slim(r) for i, r in enumerate(rows) if i < 300 or r["ultra"]]
        lag = sorted(self.lag)
        return {"day": self.day, "option_day": self.opt_day, "now": now.strftime("%H:%M:%S"), "top": TOP, "live": self.active(), "index": self.index,
                "options": recent(self.orders, lambda o: slim_order(o) | {"line": self.line(o)}), "dark": recent(dark, slim_dark),
                "option_total": total(self.orders), "dark_total": total(dark), "errors": sorted(self.err), "lag": round(lag[len(lag) // 2], 1) if lag else None,
                "option_live": self.option_live(), "option_sync": self.option_sync, "dark_sync": self.dark_sync, "option_ready": bool(self.known), "dark_ready": f"{len(self.dark_done)}/{len(self.dark_names)}"
                if len(self.dark_done) < len(self.dark_names) else "", "stale": self.active() and bool(self.ok) and time.time() - self.ok.get("暗池", 0) > 30}
