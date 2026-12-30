"""重点股盘中价格监控：开盘到收盘连续运行，每 5 分钟查一次。关注价位、当日大涨大跌、急涨急跌马上发 Discord，其他的每小时合成一条。

- 价格：1 分钟线，连续两根都越过才算突破 / 跌破。付费档用全市场（SIP）实时价；免费档用 IEX 实时价（只有一家交易所，可能有小偏差）
- 放量：全市场 SIP 5 分钟线，和前 10 个交易日同一时段比。付费档实时，免费档晚约 16 分钟
- 每次启动自动识别档位，订阅到期会自动退回免费档
- 不存行情、不写仓库；日志只记条数。只描述发生了什么，不判断该买该卖，不构成投资建议

python scripts/price_watch.py                          # 查一次，只打印条数
python scripts/price_watch.py --send --minutes 335     # 循环监控"""
from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
import alpaca_plan  # noqa: E402
import discord_message as dm  # noqa: E402
from quant_lab import alpaca_data as ad  # noqa: E402

NY = ad.NY
ETF = {"SPY", "QQQ", "IWM", "DIA", "SOXX"}
STEPS = {True: (0.01, 0.02, 0.03), False: (0.03, 0.05, 0.08)}       # ETF / 个股 的当日涨跌档位
BUFFER = 0.001           # 越过价位 0.1% 以上才算
SAME_LEVEL = pd.Timedelta(minutes=60)
FAST_WINDOW, FAST_GAP = pd.Timedelta(minutes=10), pd.Timedelta(minutes=30)
VOL_TIMES = 3.0
EVERY = 300


def realtime() -> bool:
    return os.getenv("APCA_REALTIME") == "1"


def focus() -> list[str]:
    lines = (ROOT / "focus.txt").read_text(encoding="utf-8").splitlines()
    return [x.strip().upper() for x in lines if x.strip() and not x.startswith("#")]


def auto_levels(d: pd.DataFrame) -> list[tuple[float, str]]:
    """由完整日线算出的价位；d 只含今天以前。"""
    out = [(d["High"].iloc[-1], "昨日高点"), (d["Low"].iloc[-1], "昨日低点")]
    if len(d) >= 20:
        out += [(d["High"].tail(20).max(), "20日高点"), (d["Low"].tail(20).min(), "20日低点")]
    out += [(d["Close"].tail(n).mean(), f"{n}日线") for n in (50, 200) if len(d) >= n]
    return [(float(p), n) for p, n in out]


def atr_pct(d: pd.DataFrame) -> float:
    pc = d["Close"].shift()
    tr = pd.concat([d["High"] - d["Low"], (d["High"] - pc).abs(), (d["Low"] - pc).abs()], axis=1).max(axis=1)
    return float(tr.tail(14).mean() / d["Close"].iloc[-1])


def merge_levels(levels: list[tuple[float, str]], gap: float = 0.003) -> list[tuple[float, str]]:
    """相距 0.3% 以内的价位合并成一条，避免同一次突破报好几行。"""
    out: list[list] = []
    for p, n in sorted(levels):
        if out and p / out[-1][0][0] - 1 <= gap:
            out[-1][0].append(p)
            out[-1][1].append(n)
        else:
            out.append([[p], [n]])
    return [(sum(p) / len(p), "、".join(dict.fromkeys(n))) for p, n in out]


class Watch:
    """一只股票当天的状态。逐根喂 1 分钟收盘价，返回新触发的说明；重启后把当天的线重喂一遍就能恢复状态。"""

    def __init__(self, sym: str, prev: float, levels: list[tuple[float, str]], atr: float):
        self.sym, self.prev, self.levels = sym, prev, merge_levels(levels)
        self.side = [1 if prev >= p else -1 for p, _ in self.levels]
        self.when: dict[tuple[int, int], pd.Timestamp] = {}
        self.steps: set[float] = set()
        self.fast = min(0.03, max(0.005, 0.35 * atr))
        self.fast_at: pd.Timestamp | None = None
        self.bars: list[tuple[pd.Timestamp, float]] = []

    def feed(self, t: pd.Timestamp, close: float) -> list[str]:
        if self.bars and t <= self.bars[-1][0]:
            return []
        self.bars.append((t, close))
        if len(self.bars) < 2:
            return []
        lo, hi = sorted((self.bars[-2][1], close))          # 连续两根都满足，单笔异常价不触发
        out = []
        for i, (p, name) in enumerate(self.levels):
            now = 1 if lo > p * (1 + BUFFER) else -1 if hi < p * (1 - BUFFER) else 0
            if now and now != self.side[i]:
                self.side[i] = now
                last = self.when.get((i, now))
                if last is None or t - last >= SAME_LEVEL:
                    self.when[(i, now)] = t
                    out.append(f"{'突破' if now > 0 else '跌破'} {p:.2f}（{name}）")
        up, down = lo / self.prev - 1, hi / self.prev - 1
        hit = [s for s in STEPS[self.sym in ETF] for s in (s, -s) if s not in self.steps and (up >= s if s > 0 else down <= s)]
        if hit:
            self.steps |= set(hit)
            top = max(hit, key=abs)
            out.append(f"当日{'涨' if top > 0 else '跌'}幅超过 {abs(top):.0%}")
        old = [c for u, c in self.bars if u <= t - FAST_WINDOW]
        if old and t - FAST_WINDOW - max(u for u, _ in self.bars if u <= t - FAST_WINDOW) <= pd.Timedelta(minutes=5):
            chg = close / old[-1] - 1
            if abs(chg) >= self.fast and np.sign(self.bars[-2][1] / old[-1] - 1) == np.sign(chg) and (self.fast_at is None or t - self.fast_at >= FAST_GAP):
                self.fast_at = t
                out.append(f"10 分钟{'急涨' if chg > 0 else '急跌'} {chg:+.1%}")
        return out


def minute_bars(symbols: list[str], start: pd.Timestamp) -> dict[str, pd.Series]:
    out: dict[str, list] = {}
    params = {"symbols": ",".join(symbols), "timeframe": "1Min", "start": ad._iso(start), "limit": 10000, "adjustment": "split", "feed": "sip" if realtime() else "iex"}
    for page in ad._paged(f"{ad.BASE}/bars", params, "bars"):
        for s, rows in page.items():
            out.setdefault(s, []).extend(rows)
    return {s: pd.Series([float(r["c"]) for r in rows], index=pd.to_datetime([r["t"] for r in rows], utc=True).tz_convert(NY)).sort_index() for s, rows in out.items() if rows}


def usual_volume(symbols: list[str], day: pd.Timestamp, sessions: int = 10) -> dict[str, pd.Series]:
    """前 10 个交易日同一时段（5 分钟）的平均成交量。"""
    hist = ad.bars(symbols, day - pd.Timedelta(days=18), day, timeframe="5Min", adjustment="split")
    out = {}
    for s, d in hist.items():
        v = d["Volume"].between_time("09:30", "15:55")
        v = v[v.index.normalize().isin(sorted(set(v.index.normalize()))[-sessions:])]
        if len(v):
            out[s] = v.groupby(v.index.strftime("%H:%M")).mean()
    return out


def volume_alerts(bars: dict[str, pd.DataFrame], usual: dict[str, pd.Series], seen: dict[str, pd.Timestamp], close: pd.Timestamp) -> dict[str, str]:
    out = {}
    done = pd.Timestamp(ad._default_end()).tz_convert(NY)
    for s, d in bars.items():
        d = d[(d.index + pd.Timedelta(minutes=5) <= done) & (d.index < close)]
        if d.empty or s not in usual:
            continue
        t, v = d.index[-1], float(d["Volume"].iloc[-1])
        base = usual[s].get(t.strftime("%H:%M"))
        if base and v >= VOL_TIMES * base and (s not in seen or t - seen[s] >= FAST_GAP):
            seen[s] = t
            late = "" if realtime() else "（全市场数据，晚约 16 分钟）"
            out[s] = f"{t:%H:%M} 起 5 分钟放量 {v / base:.1f} 倍，这 5 分钟价格 {d['Close'].iloc[-1] / d['Open'].iloc[-1] - 1:+.1%}{late}"
    return out


def text(events: dict[str, dict], now: pd.Timestamp) -> str:
    L = [f"🔔 **重点股盘中提醒**｜{now:%H:%M} ET"]
    for s, e in events.items():
        head = f"**{s}** {e['价']:.2f}（{e['涨跌']:+.1%}）" if e.get("价") else f"**{s}**"
        L.append(f"• {head}：" + "；".join(e["事"]))
    return "\n".join(L + [("价格为全市场实时价。" if realtime() else "价格为 IEX 实时价，和全市场可能有小偏差。") + "只描述行情，不构成投资建议。"])


URGENT = ("关注价位", "当日涨", "当日跌", "10 分钟急")
DIGEST = pd.Timedelta(minutes=60)


def split_urgent(ev: dict[str, dict]) -> tuple[dict[str, dict], dict[str, dict]]:
    """马上发：你设的关注价位、当日大涨大跌、10 分钟急涨急跌。其他（均线、前高前低、放量）留到每小时小结。"""
    now = {s: e for s, e in ev.items() if any(u in m for m in e["事"] for u in URGENT)}
    return now, {s: e for s, e in ev.items() if s not in now}


def add_later(later: dict[str, dict], ev: dict[str, dict], t: pd.Timestamp) -> None:
    for s, e in ev.items():
        box = later.setdefault(s, {"事": []})
        box["事"] += [f"{t:%H:%M} {m}" for m in e["事"]]
        box.update({k: e[k] for k in ("价", "涨跌") if k in e})


def digest(later: dict[str, dict], now: pd.Timestamp) -> str:
    """每小时小结：每只最多留最近 3 条。"""
    short = {s: e | {"事": e["事"][-3:] + ([f"另有 {len(e['事']) - 3} 条较早的"] if len(e["事"]) > 3 else [])} for s, e in later.items()}
    return text(short, now).replace("重点股盘中提醒", "重点股每小时小结", 1)


def send(msg: str) -> bool:
    os.environ["MESSAGE"] = msg
    return dm.main(["--send"]) == 0


def session(now: pd.Timestamp) -> tuple[pd.Timestamp, pd.Timestamp] | None:
    day = str(now.date())
    for r in ad.market_calendar(day, day):
        if r["date"] == day:
            return pd.Timestamp(f"{day} {r['open']}", tz=NY), pd.Timestamp(f"{day} {r['close']}", tz=NY)
    return None


def custom_levels() -> dict[str, list[tuple[float, str]]]:
    p = ROOT / "shared/监测价位.csv"
    if not p.is_file():
        return {}
    d = pd.read_csv(p)
    return {s: [(float(r["价位"]), f"关注价位 {float(r['价位']):g}") for _, r in g.iterrows()] for s, g in d.groupby("代码")}


def build(symbols: list[str], day: pd.Timestamp) -> dict[str, Watch]:
    hist = ad.bars(symbols, day - pd.Timedelta(days=310), day, timeframe="1Day", adjustment="split")
    mine, out = custom_levels(), {}
    for s in symbols:
        d = hist.get(s, pd.DataFrame())
        d = d[d.index.normalize() < day] if len(d) else d
        if len(d) >= 2:
            prev = float(d["Close"].iloc[-1])
            near = [x for x in auto_levels(d) + mine.get(s, []) if abs(x[0] / prev - 1) <= 0.15]
            out[s] = Watch(s, prev, near, atr_pct(d))
    return out


def relay(yes: bool, closed: bool = False) -> None:
    """告诉工作流：要不要叫下一班；是不是一直看到了收盘（虚拟盘接着对账）。"""
    p = os.getenv("GITHUB_OUTPUT")
    if p:
        with open(p, "a", encoding="utf-8") as f:
            f.write(f"relay={'true' if yes else 'false'}\nclosed={'true' if closed else 'false'}\n")


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--send", action="store_true")
    ap.add_argument("--minutes", type=float, default=0)
    a = ap.parse_args(argv)
    stop = time.time() + a.minutes * 60
    now = pd.Timestamp.now(tz=NY)
    hours = session(now)
    if hours is None or now >= hours[1]:
        print("今天休市或已收盘")
        relay(False)
        return 0
    open_, close = hours
    if a.minutes and now < open_:
        time.sleep(max(0.0, min((open_ - now).total_seconds() + 120, stop - time.time())))
    if alpaca_plan.detect() == "plus":
        os.environ["APCA_REALTIME"] = "1"
    else:
        os.environ.pop("APCA_REALTIME", None)
    print("价格来源：" + ("全市场实时（付费档）" if realtime() else "IEX 实时（免费档）"))
    symbols, day = focus(), open_.normalize()
    watch = build(symbols, day)
    print(f"监控 {len(watch)} / {len(symbols)} 只")
    if not watch:
        relay(False)
        return 1
    try:
        usual = usual_volume(list(watch), day)
    except Exception as e:  # noqa: BLE001
        usual = {}
        print("平时成交量取数失败：", type(e).__name__)
    begun = pd.Timestamp.now(tz=NY)
    # 开盘附近启动：从头报；中途接班：之前的只恢复状态，不重发
    quiet = open_ if begun <= open_ + pd.Timedelta(minutes=15) else begun - pd.Timedelta(minutes=6)
    vol_seen: dict[str, pd.Timestamp] = {}
    sent = checks = fails = 0
    later: dict[str, dict] = {}
    later_at = begun
    while True:
        now, ev = pd.Timestamp.now(tz=NY), {}
        try:
            px = minute_bars(list(watch), open_)
            checks += 1
        except Exception as e:  # noqa: BLE001
            px, fails = {}, fails + 1
            print("价格取数失败：", type(e).__name__)
        for s, ser in px.items():
            w = watch.get(s)
            if w is None:
                continue
            for t, c in ser[ser.index < close].items():
                got = w.feed(t, c)
                if got and t >= quiet:
                    e = ev.setdefault(s, {"事": []})
                    e["事"] += got
            if s in ev:
                last = w.bars[-1][1]
                ev[s] |= {"价": last, "涨跌": last / w.prev - 1}
        if usual:
            try:
                recent = ad.bars(list(watch), max(open_, now - pd.Timedelta(minutes=45)), timeframe="5Min", adjustment="split") if now >= open_ + pd.Timedelta(minutes=22) else {}
                for s, m in volume_alerts(recent, usual, vol_seen, close).items():
                    ev.setdefault(s, {"事": []})["事"].append(m)
            except Exception as e:  # noqa: BLE001
                fails += 1
                print("成交量取数失败：", type(e).__name__)
        print(f"{now:%H:%M} 有行情 {len(px)} 只，触发 {len(ev)} 只", flush=True)
        urgent, rest = split_urgent(ev)
        add_later(later, rest, now)
        if a.send and urgent:
            sent += bool(send(text(urgent, now)))
        now = pd.Timestamp.now(tz=NY)
        done = now >= close + pd.Timedelta(minutes=2) or time.time() + EVERY > stop
        if later and (done or now - later_at >= DIGEST):
            if a.send and send(digest(later, now)):
                sent += 1
                later = {}
            later_at = now
        if done:
            break
        time.sleep(max(1.0, EVERY - time.time() % EVERY + 5))          # 对齐到整 5 分钟后 5 秒
    print(f"结束：检查 {checks} 次，发送 {sent} 条，失败 {fails} 次")
    relay(bool(a.minutes) and now < close - pd.Timedelta(minutes=5), bool(a.minutes) and now >= close)
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
