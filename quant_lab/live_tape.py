"""盘中大单流水：给电脑窗口用（scripts/live_window.py）。只读行情，不存盘，不下单。

- 只用 REST 轮询，不占用期权实时流；那条连接留给 GitHub 上的录制（option-sides.yml）。
- 期权：成交额 ≥100 万的合约每几秒查一次新成交；全部合约名单在后台循环刷新，新冒出来的合约从开盘补起。
- 方向：热门合约每秒记一次买卖价，用成交之前的那个判断；没记到就是 ❓，不猜。
- 暗池：场外单笔 ≥500 万；颜色是 Lee-Ready 推断，只作参考。美股 2026-12-06 起 23 小时交易：交易日从前一晚 21:00 到当天 20:00，
  夜盘（21:00–04:00）单子小，门槛 100 万。期权没有夜盘，晚上显示上一个交易日的。
"""
from __future__ import annotations

import sys
import threading
import time
from collections import defaultdict, deque
from concurrent.futures import ThreadPoolExecutor
from io import BytesIO

import pandas as pd

from quant_lab import alpaca_data as ad
from quant_lab import darkpool_board as db
from quant_lab import live_monitor as lm
from quant_lab import option_flow as of
from quant_lab import option_sides as sides
from quant_lab import sip_sessions as ss

TOP = ["SPY", "QQQ", "IWM", "SMH", "TSLA", "SPCX"]  # 用户 2026-12-23：窗口顶部和“重点”按钮
ULTRA, ULTRA_INDEX = 5_000_000, 10_000_000  # 期权超大单：个股和 ETF / SPX 和 NDX（用户 2026-12-23）
STEP, OVERLAP, WIDE = 3.0, 10, 90  # 每轮间隔；每轮往回多查几秒；每 10 轮多查 90 秒，接住晚到的成交
POLL_TOP = 2000  # 每秒记报价的合约数：今天成交额最大的，和 GitHub 录制同一做法
NIGHT, AFTER = pd.Timedelta(hours=12, minutes=30), pd.Timedelta(hours=4)  # 开盘前 12.5 小时 = 前一晚 21:00；收盘后 4 小时
NIGHT_BIG = 1_000_000
PRIOR_NS = 3_000_000_000  # 成交前的报价最多用 3 秒内记下的
WORDS = {"看多": "bull", "看空": "bear", "中间": "mid", "偏买": "bull", "偏卖": "bear"}
ROOT_OF = {r: t for t in lm.OPTIONS for r in lm.ROOTS.get(t, (t,))}


def stamp(ns: int) -> str:
    return pd.Timestamp(ns, tz="UTC").tz_convert(ad.NY).strftime("%H:%M:%S.%f")[:-3]


def ultra(kind: str, ticker: str, money: float) -> bool:
    return money >= (db.ULTRA if kind == "dark" else ULTRA_INDEX if ticker in lm.INDEX_PROXY else ULTRA)


def merge_combos(rows: list[dict], gap_ns: int = 300_000_000) -> list[dict]:
    """组合单合成一条：同一只股票、相隔 0.3 秒内成交的组合腿。组合不分多空（side = combo）。rows 按时间倒序。

    交易所不公布哪几腿属于同一张单，同一瞬间的两张组合可能被合在一起；只影响显示，不影响存档。
    """
    out, open_ = [], {}
    for r in rows:
        if not r["multi"]:
            out.append(r)
            continue
        g = open_.get(r["ticker"])
        if g is None or g["_low"] - r["ns"] > gap_ns:
            g = open_[r["ticker"]] = {**r, "side": "combo", "legs": {}, "money": 0.0, "ultra": False}
            out.append(g)
        g["_low"], g["id"] = r["ns"], min(g["id"], r["id"])
        g["money"] += r["money"]
        g["ultra"] = g["ultra"] or r["ultra"]
        leg = g["legs"].setdefault((r["exp"], r["strike"], r["right"]), {"exp": r["exp"], "strike": r["strike"], "right": r["right"], "size": 0, "money": 0.0})
        leg["size"] += r["size"]
        leg["money"] += r["money"]
    for g in out:
        if "legs" in g:
            g["legs"] = sorted(g["legs"].values(), key=lambda x: -x["money"])
            del g["_low"]
    return out


class Book:
    """去重后的大单。同一毫秒同价同量的几笔算几笔：每次查询里数到几笔，就取历次的最大值。"""

    def __init__(self):
        self.rows, self.lock, self.seq = {}, threading.Lock(), 0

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
        self.index: list[dict] = []
        self.ok: dict[str, float] = {}  # 每个环节最近一次成功的时间
        self.err: dict[str, str] = {}
        self.archive = self.snapshots = None  # 读私库存档、读 GitHub 盘中录制；由 live_window 提供，没有也能用
        self.reset_stock(None, None)
        self.reset_option(None, None)

    def reset_stock(self, day: str | None, bounds) -> None:
        self.day, self.bounds, self.dark, self.dark_done = day, bounds, Book(), set()
        self.dark_sync: str | None = None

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
        self.market_ns = 0
        self.lag: deque = deque(maxlen=200)

    # ---------- 期权 ----------
    def scan_chain(self, root: str) -> None:
        got = of.chain(root, self.opt_day, lm.session(), feed="opra")
        self.traded[root] = {c: v["premium"] for c, v in got.items()}
        self.premium |= {c: v["premium"] for c, v in got.items() if v["premium"] >= lm.OPT_MIN}

    def side(self, symbol: str, right: str, price: float, ns: int, size: float) -> str:
        prior = after = None
        for row, got in reversed(list(self.quotes.get(symbol, ()))):
            if row[2] > ns:
                after = row  # 没有成交前的，就用成交后 1.5 秒内最早的（sides.direction 会检查）
            else:
                prior = row if got >= ns - PRIOR_NS else None
                break
        return sides.direction(right, price, ns, prior or self.recorded.get(sides.key(symbol, ns, price, size)) or after)

    def option_trade(self, t: dict) -> tuple[tuple, dict] | None:
        """一笔原始成交 → 窗口的一行；不够大或深度价内返回 None。"""
        k, ns = of.parse(t["symbol"]), sides.trade_ns(t["time"])
        ticker = ROOT_OF[of.OCC.match(t["symbol"])[1]]
        if t["premium"] < lm.OPT_MIN_BY.get(ticker, lm.OPT_MIN):
            return None
        at = pd.Timestamp(t["time"]).tz_convert(ad.NY)
        proxy, _ = lm.INDEX_PROXY.get(ticker, (ticker, 1.0))
        path = self.paths.get(proxy, pd.Series(dtype=float))
        if len(path) and (ticker not in lm.INDEX_PROXY or ticker in self.ratio):
            here = lm.spot_at(path, at, float(path.iloc[-1])) * self.ratio.get(ticker, 1.0)
            if (1 - k["strike"] / here if k["right"] == "C" else k["strike"] / here - 1) > lm.OPT_ITM:
                return None
        return (t["symbol"], ns, t["price"], t["size"]), {
            "ns": ns, "time": at.strftime("%H:%M:%S"), "ticker": ticker, "right": k["right"], "strike": k["strike"], "exp": k["expiration"],
            "price": t["price"], "size": t["size"], "money": t["premium"], "multi": t["multi"], "symbol": t["symbol"],
            "side": self.side(t["symbol"], k["right"], t["price"], ns, t["size"]), "ultra": ultra("option", ticker, t["premium"])}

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
                r["side"] = self.side(r["symbol"], r["right"], r["price"], r["ns"], r["size"])
        if live:
            self.lag.extend((time.time_ns() - r["ns"]) / 1e9 for r in fresh)

    def poll_options(self, ex, back: int) -> None:
        start = max(self.opt_bounds[0], pd.Timestamp.now(tz=ad.NY) - pd.Timedelta(seconds=back))
        ready = [c for c in self.premium if c in self.known]
        new = [c for c in self.premium if c not in self.known]
        list(ex.map(lambda x: self.fetch_options(x, start, True), [ready[i:i + 100] for i in range(0, len(ready), 100)]))

        def backfill(part):
            self.fetch_options(part, self.opt_bounds[0], False)
            self.known.update(dict.fromkeys(part, time.time()))
        list(ex.map(backfill, [new[i:i + 100] for i in range(0, len(new), 100)]))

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
                    if r.get("x") != ad.OFF_EXCHANGE or r["p"] * r["s"] < NIGHT_BIG:
                        continue
                    t = pd.Timestamp(r["t"]).tz_convert(ad.NY)
                    night = t < self.bounds[0] - db.PRE_OPEN
                    if not night and r["p"] * r["s"] < db.BIG:
                        continue
                    key = (s, sides.trade_ns(r["t"]), float(r["p"]), float(r["s"]))
                    if r.get("u") in db.VOID:
                        self.dark.drop(key)
                        continue
                    found.append((key, {"ns": key[1], "time": t.strftime("%H:%M:%S"), "ticker": s, "price": key[2], "size": key[3], "money": key[2] * key[3],
                                        "when": "夜盘" if night else "盘前" if t < self.bounds[0] else "盘后" if t >= self.bounds[1] else "", "side": "unk", "at": t,
                                        "prev": prev.get(s), "ultra": ultra("dark", s, key[2] * key[3])}))
        for row in self.dark.add(found):
            try:
                ref = db.ref_side(row["price"], db.prior_quote(row["ticker"], row["at"], lm.session()), row["prev"])
            except Exception:  # 报价没取到：不标颜色
                ref = "unknown"
            row["side"] = {"buy": "bull", "sell": "bear"}.get(ref, "unk")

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
                got = self.option_trade({"symbol": x["合约"], "premium": float(x["成交额"]), "size": x["张数"], "price": float(x["价格"]), "multi": x["组合单"] == "是", "time": at.isoformat()})
                key = (x["合约"], x["时间"], float(x["价格"]), int(x["张数"]))
            else:
                night = x["时段"] == "夜盘"
                if night:  # 夜盘从前一晚（可能隔着周末）算起
                    start = self.bounds[0] - NIGHT
                    at = pd.Timestamp(f"{start.date()} {x['时间']}", tz=ad.NY)
                    at += pd.Timedelta(days=1) if at < start else pd.Timedelta(0)
                money = float(x["价格"]) * float(x["股数"])
                if x["代码"] not in self.dark_names or x["作废"] == "是" or money < (NIGHT_BIG if night else db.BIG):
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
        extra = sum(map(len, mine.values()))
        text = f"和私库一致 {rows} 笔{f'（刚补 {added} 笔）' if added else ''}" if not extra else f"私库 {rows} 笔，窗口多 {extra} 笔"
        if kind == "option":
            self.option_sync = text
        else:
            self.dark_sync = text

    def sync(self) -> None:
        self.reconcile("option")
        self.reconcile("dark")

    def use_recorded(self) -> None:
        """盘中：GitHub 录到的方向和 Discord、私库用的是同一份，有就以它为准。"""
        self.recorded = (self.snapshots or sides.load)(self.opt_day)["quotes"] if not self.option_sync else self.recorded
        for r in self.options.all():
            if q := self.recorded.get(sides.key(r["symbol"], r["ns"], r["price"], r["size"])):
                side = sides.direction(r["right"], r["price"], r["ns"], q)
                r["side"] = side if side != "unk" else r["side"]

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
            self.multi, self.void = of.condition_sets(ad._get(f"{of.BASE}/meta/conditions/trade", {}, lm.session()))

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

        pools = {k: ThreadPoolExecutor(v) for k, v in {"opt": 10, "quote": 8, "chain": 4, "dark": 4}.items()}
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
        loop("方向补录", 300, recorded, 1800)
        loop("私库对账", 600, archived, 600)

    def state(self) -> dict:
        now, opts, dark = pd.Timestamp.now(tz=ad.NY), self.options.all(), self.dark.all()

        def total(rows):
            out: dict[str, dict] = {}
            for r in rows:
                b = out.setdefault(r["ticker"], {"ticker": r["ticker"], "n": 0, "money": 0.0, "bull": 0.0, "bear": 0.0, "unk": 0.0, "mid": 0.0, "combo": 0.0, "ultra": 0})
                b["n"] += 1
                b["money"] += r["money"]
                b["combo" if r.get("multi") else r["side"]] += r["money"]
                b["ultra"] += r["ultra"]
            return sorted(out.values(), key=lambda b: -b["money"])

        def show(rows):  # 最新 300 笔，加上全天所有超大单
            return [{k: v for k, v in r.items() if k not in ("at", "prev", "ns", "symbol")} for i, r in enumerate(rows) if i < 300 or r["ultra"]]
        lag = sorted(self.lag)
        return {"day": self.day, "option_day": self.opt_day, "now": now.strftime("%H:%M:%S"), "top": TOP, "live": self.active(), "index": self.index, "options": show(merge_combos(opts)), "dark": show(dark),
                "option_total": total(opts), "dark_total": total(dark), "errors": sorted(self.err), "lag": round(lag[len(lag) // 2], 1) if lag else None,
                "option_live": self.option_live(), "option_sync": self.option_sync, "dark_sync": self.dark_sync, "option_ready": bool(self.known), "dark_ready": f"{len(self.dark_done)}/{len(self.dark_names)}"
                if len(self.dark_done) < len(self.dark_names) else "", "stale": self.active() and bool(self.ok) and time.time() - self.ok.get("暗池", 0) > 30}
