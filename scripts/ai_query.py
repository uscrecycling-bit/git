"""让 ChatGPT、Muse 等 AI 自己点查一只股票（用户 2026-12-23）：不用 MCP、不给它们钥匙。

AI 在私库 sqrc-data 新建文件 query/ask/<代码>.txt（内容随意），盘中运行的 scripts/live_feed.py 看到后取数，
把结果写进 query/answer/<代码>.md 和 <代码>_kline.csv，并删掉请求文件。
FLOW_TODAY.txt = 今日资金方向，BIG_ORDERS.txt = 大盘和大单。
只认文件名，不读内容、不执行任何东西；只读行情，不碰账户。日志公开，只写条数和错误类型。
"""
from __future__ import annotations

import re
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd

from quant_lab import alpaca_data as ad

ASK, ANSWER = "query/ask", "query/answer"
SPECIAL = ("FLOW_TODAY", "BIG_ORDERS")
PER_ROUND, PER_HOUR = 3, 30
README = """# 点查：想查哪只股票，自己下单取数（只读行情）

**怎么用（ChatGPT、Muse、Grok 都一样）**
1. 在 main 分支新建文件 `query/ask/NVDA.txt`（换成要查的代码，内容随便写一个字）。
2. 等 1–3 分钟，读 `query/answer/NVDA.md`（今天价格、资金、暗池、期权大单）和 `query/answer/NVDA_kline.csv`（日线、5 分钟线）。
3. 先核对“更新时间”是不是刚刚。请求文件消失 = 已处理。

| 文件名 | 查什么 |
|---|---|
| `NVDA.txt` 这样的股票代码 | 单只股票 |
| `FLOW_TODAY.txt` | 今日资金方向（主要指数、板块和大盘股） |
| `BIG_ORDERS.txt` | 大盘、暗池大单、期权大单 |

- 文件名前面可以加自己的名字，如 `muse-1551-NVDA.txt`，程序只看最后一段；结果仍写在 `query/answer/NVDA.md`。
- 文件名不对时，会写进 `query/answer/ERROR.md`。
- 只在美股交易时段有人接单；收盘后新建的请求，下个交易日开盘才处理。
- 每小时最多 30 次，每轮最多 3 个，超过的排队。
- 只能新建 `query/ask/` 里的文件，不要动私库其他文件。不要放钥匙、密码。
- 买卖方向是推断的；场外成交含券商内部撮合；期权大单分不出买还是卖。
- 不是买卖信号，不能下单。原始数字不要发到公开的地方。
"""


def git(folder: Path, *a: str) -> bool:
    return subprocess.run(["git", "-C", str(folder), *a], capture_output=True).returncode == 0


def valid(name: str) -> bool:
    return name in SPECIAL or bool(re.fullmatch(r"[A-Z]{1,5}(\.[A-Z])?", name))


def wanted(stem: str) -> str:
    """文件名里要查什么：NVDA，或带前缀的 muse-20261223-1551-NVDA（取最后一段）。"""
    return stem.strip().upper().rsplit("-", 1)[-1].strip()


def pending(folder: Path) -> list[tuple[Path, str]]:
    box = folder / ASK
    found = [(p, wanted(p.stem)) for p in sorted(box.glob("*.txt")) if p.is_file() or p.is_symlink()] if box.is_dir() else []
    return sorted(found, key=lambda x: (x[1] in SPECIAL, x[1]))  # 单只股票快，先做


def _try(fn):
    from quant_lab import sip_sessions as ss
    try:
        return fn(), ""
    except Exception as e:  # noqa: BLE001
        return None, ss.fetch_error(e) if not isinstance(e, ValueError) else "没有成交"


def day_trades(symbol: str, start: pd.Timestamp, end: pd.Timestamp, parts: int = 12) -> pd.DataFrame:
    """把一天切成几段同时取，热门股从几分钟降到几十秒；每段左闭右开，不重复不遗漏。"""
    from quant_lab import live_monitor as lm

    cuts = [start + (end - start) * i / parts for i in range(parts + 1)]

    def part(i: int) -> pd.DataFrame:
        a, b = cuts[i], cuts[i + 1]
        t = ad.trades(symbol, a, b + pd.Timedelta(seconds=1), lm.session())
        return t[(t.index >= a) & ((t.index <= b) if i == parts - 1 else (t.index < b))] if len(t) else t
    with ThreadPoolExecutor(6) as ex:
        got = [t for t in ex.map(part, range(parts)) if len(t)]
    if not got:
        raise ValueError("没有成交")
    return pd.concat(got)


def stock(symbol: str, now: pd.Timestamp) -> tuple[str, pd.DataFrame]:
    """一只股票：每一项单独取，取不到就写“没读到”，不影响其他项。"""
    import alpaca_live_monitor as am

    from quant_lab import live_flow as fl
    from quant_lab import live_monitor as lm
    from quant_lab import option_flow as of
    from quant_lab import sip_sessions as ss

    today = str(now.date())
    bounds = next(iter(ss.session_schedule(today, today).values()), None)
    live = bounds is not None and now > bounds[0]

    def options():
        multi, void = of.condition_sets(ad._get(f"{of.BASE}/meta/conditions/trade", {}, lm.session()))
        return lm.option_row(symbol, today, win, multi, void, bounds)

    with ThreadPoolExecutor(4) as ex:  # 四项同时取
        jobs = {"bars": ex.submit(_try, lambda: am.stock_bars(symbol, now))}
        if live:
            win = {"start": bounds[0], "end": now, "final": False, "slot": ""}
            jobs["flow"] = ex.submit(_try, lambda: fl.one(symbol, bounds, min(now, bounds[1]), None, day_trades(symbol, bounds[0], min(now, bounds[1]))))
            jobs["dark"] = ex.submit(_try, lambda: lm.dark_row(symbol, bounds, win))
            jobs["options"] = ex.submit(_try, options)
        got = {k: j.result() for k, j in jobs.items()}
    bars, err = got["bars"]
    daily, m5 = (bars or {}).get("daily") or [], (bars or {}).get("m5") or []
    out = [f"# {symbol} 点查", "", f"更新时间：{now:%Y-%m-%d %H:%M:%S} ET", "来源：Alpaca 全市场行情（SIP / OPRA）", ""]
    if not daily:
        return "\n".join(out + [f"没有读到行情（{err or '代码可能不对'}）。"]) + "\n", pd.DataFrame()
    past = [r for r in daily if r[0][:10] < today]
    cur = next((r for r in reversed(daily) if r[0][:10] == today), None)
    closes = [float(r[4]) for r in past]
    px = float(m5[-1][4]) if m5 else float((cur or daily[-1])[4])
    prev = closes[-1] if closes else None
    out += ["## 价格", f"- 现价 {px:.2f}" + (f"，比昨收 {prev:.2f} {px / prev - 1:+.2%}" if prev else "")]
    if m5:
        out.append(f"- 最近一根 5 分钟线开始于 {m5[-1][0][:16]} ET")
    if cur:
        out.append(f"- 今日 开 {cur[1]:.2f} 高 {cur[2]:.2f} 低 {cur[3]:.2f}，成交量 {cur[5]:,.0f}")
    pace = (bars or {}).get("pace") or []
    base = [p[1] for p in pace[:-1] if p[1] > 0]
    if len(base) >= 5 and pace[-1][0] == today:
        out.append(f"- 到这个时刻的成交量是平时的 {pace[-1][1] / (sum(base) / len(base)):.2f} 倍")
    for n in (20, 50, 200):
        if len(closes) >= n:
            ma = sum(closes[-n:]) / n
            out.append(f"- {n}日线 {ma:.2f}，现价离它 {px / ma - 1:+.1%}（算到昨天）")
    if not live:
        out += ["", "现在不在交易时段，没有今天的资金、暗池和期权。"]
    else:
        f, err = got["flow"]
        out += ["", "## 今天资金（主动买卖差额，美元，方向为推断）"]
        out.append(f"- 没读到（{err}）" if f is None else
                   f"- 主动净额 {fl.signed_money(f['net'])}（占场内成交 {f['share']:+.1%}），其中单笔 ≥20 万 {fl.signed_money(f['big'])}，近一小时 {fl.signed_money(f['last_hour'])}")
        d, err = got["dark"]
        out += ["", "## 场外大单（单笔 ≥500 万，含暗池和券商内部撮合）"]
        if d is None:
            out.append(f"- 没读到（{err}）")
        else:
            out.append(f"- {d['trades']} 笔，推断买 {lm.money(d['ref_buy_notional'])} / 卖 {lm.money(d['ref_sell_notional'])}")
            for t, p, v, ref, special, _ in sorted(d["prints"], key=lambda x: -x[2])[:10]:
                out.append(f"- {t} {lm.money(v)} @{p:.2f} {'方向不可靠' if special else {'buy': '偏买', 'sell': '偏卖'}.get(ref, '方向不明')}")
        o, err = got["options"]
        out += ["", "## 期权大单（单笔 ≥100 万，不含价内超过 5% 的，分不出买卖）"]
        if o is None:
            out.append(f"- 没读到（{err}）")
        else:
            b = o["board"]
            out.append(f"- {b['trades']} 笔，共 {lm.money(b['premium'])}：单腿看涨 {lm.money(b['C_premium'])}、单腿看跌 {lm.money(b['P_premium'])}、组合 {lm.money(b['multi_premium'])}")
            out += [f"- {lm.leg(t)}{'（组合）' if t['multi'] else ''}" for t in o["top_single"] + o["top_multi"]]
            if o["delayed"]:
                out.append("- 期权快照晚 15 分钟")
    out += ["", "只描述行情，不是买卖信号，不构成投资建议。"]
    col = ["时间", "开", "高", "低", "收", "量"]
    k = pd.concat([pd.DataFrame([r[:6] for r in rows], columns=col).assign(周期=name) for name, rows in (("日线", daily), ("5分钟", m5)) if rows])
    return "\n".join(out) + "\n", k[["周期", *col]]


def answer(name: str, now: pd.Timestamp) -> tuple[str, pd.DataFrame]:
    if name == "FLOW_TODAY":
        from quant_lab import live_flow as fl
        return f"# 今日资金方向\n\n更新时间：{now:%Y-%m-%d %H:%M:%S} ET\n\n{fl.render(fl.collect(now))['text']}\n", pd.DataFrame()
    if name == "BIG_ORDERS":
        import live_feed
        return live_feed.orders(now), pd.DataFrame()
    return stock(name, now)


class Desk:
    """接单：每轮先拉私库，再处理请求。"""

    def __init__(self, folder: Path, save):
        self.folder, self.save, self.done = folder, save, []
        (folder / ANSWER).mkdir(parents=True, exist_ok=True)
        (folder / "query/README.md").write_text(README, encoding="utf-8")

    def round(self) -> int:
        git(self.folder, "pull", "-q", "--rebase")
        self.done = [t for t in self.done if time.time() - t < 3600]
        n = 0
        for path, name in pending(self.folder)[:PER_ROUND]:
            if len(self.done) >= PER_HOUR:
                break
            path.unlink()
            if not valid(name):
                print("点查：文件名不对，跳过")
                (self.folder / ANSWER / "ERROR.md").write_text(
                    f"# 有一个请求没处理\n\n时间：{pd.Timestamp.now(tz=ad.NY):%Y-%m-%d %H:%M:%S} ET\n\n文件名不对。请用 `query/ask/NVDA.txt` 这样的名字，一个文件只查一只。\n", encoding="utf-8")
                n += 1
                continue
            self.done.append(time.time())
            now = pd.Timestamp.now(tz=ad.NY)
            box = self.folder / ANSWER
            try:
                text, k = answer(name, now)
                if len(k):
                    k.to_csv(box / f"{name}_kline.csv", index=False)
                print(f"点查：完成 1 个，用时 {(pd.Timestamp.now(tz=ad.NY) - now).total_seconds():.0f} 秒", flush=True)
            except Exception as e:  # noqa: BLE001  日志公开，只写错误类型
                text = f"# {name}\n\n更新时间：{now:%Y-%m-%d %H:%M:%S} ET\n\n取数失败（{type(e).__name__}），请再新建一次请求。\n"
                print("点查失败：", type(e).__name__, flush=True)
            (box / f"{name}.md").write_text(text, encoding="utf-8")
            n += 1
            self._push()  # 查完一个就写回，不等其他的
        self._push()
        return n

    def _push(self) -> None:
        if not self.save(self.folder):
            print("点查结果没有存进私库")

    def wait(self, seconds: float, every: float = 20) -> None:
        end = time.time() + seconds
        while True:
            try:
                self.round()
            except Exception as e:  # noqa: BLE001
                print("点查出错：", type(e).__name__)
            left = end - time.time()
            if left <= 0:
                return
            time.sleep(max(0.5, min(every, left)))
