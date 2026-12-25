"""AI 统一数据入口（用户 2026-12-23）：ChatGPT、Muse、Grok 自己点查任意美股，不用 MCP、不给它们钥匙。

AI 在私库 sqrc-data 新建 query/ask/<请求编号>.txt（编号 = 谁-日期-时间-代码，内容随意），scripts/live_feed.py 看到后
**当场向 Alpaca 取数**，写进 query/answer/<请求编号>.md 和 _kline.csv，并删掉请求文件。
一个编号只有一份结果，所以不会撞名，也不会把上次的结果当成这次的。
只认文件名，不读内容、不执行任何东西；只读行情，不碰账户。日志公开，只写条数、用时和错误类型。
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
SYMBOL = r"[A-Z]{1,5}(?:\.[A-Z])?"
REQUEST = re.compile(rf"[A-Za-z][A-Za-z0-9]{{1,15}}-\d{{4,14}}(?:-[A-Za-z0-9]{{1,8}}){{0,2}}-({SYMBOL}|{'|'.join(SPECIAL)})")
PER_ROUND, PER_HOUR, KEEP_DAYS = 3, 30, 3
STAMP = "%Y-%m-%d %H:%M:%S"
README = """# 点查：任意美股，当场向 Alpaca 取数（只读行情）

**第 1 步：新建请求文件**（main 分支，内容写 1）
`query/ask/<谁>-<日期>-<时分秒>-<代码>.txt`，例如 `query/ask/chatgpt-20261224-093512-NVDA.txt`
- 文件名去掉 `.txt` 就是**请求编号**。每次都用当时的时间，编号不能重复用。
- 只能新建，不要修改旧文件。

**第 2 步：等 1–3 分钟，读同名结果**
`query/answer/<请求编号>.md`，K 线在 `query/answer/<请求编号>_kline.csv`
- 还没有这个文件 = 没接单，等 30 秒再读。`状态：处理中` = 再等 30 秒。
- 只有 `状态：完成` 才能用。

**第 3 步：核对后再分析**
- “请求编号”必须和自己的一样，“开始向 Alpaca 取数”必须晚于“请求时间”。对不上就是没拿到，不要用别的文件代替。
- “数据时间”是最后一笔成交的时间；收盘后或冷门股票会早一些，要照实说明。

| 代码位置写什么 | 查什么 |
|---|---|
| 任意美股代码，如 `NVDA`、`BRK.B` | 价格、K 线、主力资金、场外大单、期权大单 |
| `FLOW_TODAY` | 今日资金方向（指数、板块和大盘股），约 3 分钟 |
| `BIG_ORDERS` | 大盘、暗池大单、期权大单，约 3 分钟 |

- 接单时间：交易日 9:30 到收盘后 4 小时（通常到 20:00，美东）。其他时间的请求会等到下次开盘。
- 每小时最多 30 次；结果保留 3 天。
- 文件名不对会写进 `query/answer/ERROR.md`。
- AI 只能在 `query/ask/` 新建文件，私库其他地方只读。不要放钥匙、密码。
- 买卖方向是推断的；场外成交含券商内部撮合；期权大单分不出买还是卖。
- 不是买卖信号，不能下单。原始数字不要发到公开的地方。
"""


def git(folder: Path, *a: str) -> bool:
    return subprocess.run(["git", "-C", str(folder), *a], capture_output=True).returncode == 0


def target(rid: str) -> str | None:
    """请求编号里要查的代码；编号格式不对就是 None。"""
    m = REQUEST.fullmatch(rid)
    return m.group(1) if m else None


def pending(folder: Path) -> list[tuple[Path, str]]:
    box = folder / ASK
    found = [(p, p.stem) for p in sorted(box.glob("*.txt")) if p.is_file() or p.is_symlink()] if box.is_dir() else []
    return sorted(found, key=lambda x: (target(x[1]) in SPECIAL, x[1]))  # 单只股票快，先做


def asked_at(folder: Path, path: Path) -> pd.Timestamp | None:
    """GitHub 记录的提交时间；仍查不到就返回 None。"""
    if (folder / ".git/shallow").is_file():
        git(folder, "fetch", "-q", "--deepen=200")  # 开班前就在排队的请求，要多取一点历史才知道时间
    r = subprocess.run(["git", "-C", str(folder), "log", "-1", "--format=%H %cI", "--", str(path.relative_to(folder))], capture_output=True, text=True)
    if r.returncode or not r.stdout.strip():
        return None
    sha, at = r.stdout.split()
    shallow = folder / ".git/shallow"
    if shallow.is_file() and sha in shallow.read_text():
        return None
    return pd.Timestamp(at).tz_convert(ad.NY)


def head(rid: str, state: str, asked: pd.Timestamp | None, taken: pd.Timestamp, data: pd.Timestamp | None = None, done: pd.Timestamp | None = None) -> str:
    t = lambda x: f"{x.strftime(STAMP)} ET" if x is not None else "不明"  # noqa: E731
    out = [f"# 点查 {target(rid) or ''}".rstrip(), "", f"状态：{state}", f"请求编号：{rid}", f"请求时间：{t(asked)}", f"开始向 Alpaca 取数：{t(taken)}"]
    if done is not None:
        out += [f"数据时间：{t(data)}（最后一笔成交或统计截止）", f"完成时间：{t(done)}"]
        if data is not None:
            out.append(f"数据延迟：{max(0, (done - data).total_seconds()):.0f} 秒（完成时间 − 数据时间）")
        if asked is not None:
            out.append(f"总用时：{(done - asked).total_seconds():.0f} 秒（从请求到完成）")
    return "\n".join(out) + "\n"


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


def stock(symbol: str, now: pd.Timestamp) -> tuple[str, pd.DataFrame, pd.Timestamp | None]:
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
    last, _ = _try(lambda: ad._get(f"{ad.BASE}/{symbol}/trades/latest", {"feed": "sip"}, lm.session())["trade"])  # 最后取，数据最新
    at = pd.Timestamp(last["t"]).tz_convert(ad.NY) if last else None
    bars, err = got["bars"]
    daily, m5 = (bars or {}).get("daily") or [], (bars or {}).get("m5") or []
    out = ["来源：本次当场向 Alpaca 取数（SIP / OPRA）", ""]
    if not daily:
        return "\n".join(out + [f"没有读到行情（{err or '代码可能不对'}）。"]) + "\n", pd.DataFrame(), at
    past = [r for r in daily if r[0][:10] < today]
    cur = next((r for r in reversed(daily) if r[0][:10] == today), None)
    closes = [float(r[4]) for r in past]
    px = float(last["p"]) if last else float(m5[-1][4]) if m5 else float((cur or daily[-1])[4])
    prev = closes[-1] if closes else None
    out += ["## 价格", f"- 最新成交价 {px:.2f}（含盘前盘后）" + (f"，比昨收 {prev:.2f} {px / prev - 1:+.2%}" if prev else "")]
    if m5:
        out.append(f"- 最近一根 5 分钟线开始于 {m5[-1][0][:16]} ET")
    if cur:
        out.append(f"- 今日 开 {cur[1]:.2f} 高 {cur[2]:.2f} 低 {cur[3]:.2f}{f' 收 {cur[4]:.2f}' if bounds is not None and now >= bounds[1] else ''}，成交量 {cur[5]:,.0f}")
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
            out.append(f"- {b['trades']} 笔，共 {lm.money(b['premium'])}：单腿看涨 {lm.money(o['single_call_premium'])}、单腿看跌 {lm.money(o['single_put_premium'])}、组合 {lm.money(o['multileg_premium'])}")
            out += [f"- {lm.leg(t)}{'（组合）' if t['multi'] else ''}" for t in o["top_single"] + o["top_multi"]]
            if o["delayed"]:
                out.append("- 期权快照晚 15 分钟")
    out += ["", "只描述行情，不是买卖信号，不构成投资建议。"]
    col = ["时间", "开", "高", "低", "收", "量"]
    k = pd.concat([pd.DataFrame([r[:6] for r in rows], columns=col).assign(周期=name) for name, rows in (("日线", daily), ("5分钟", m5)) if rows])
    return "\n".join(out) + "\n", k[["周期", *col]], at


def cutoff(now: pd.Timestamp) -> pd.Timestamp:
    """资金只统计到收盘。"""
    from quant_lab import sip_sessions as ss
    b = next(iter(ss.session_schedule(str(now.date()), str(now.date())).values()), None)
    return min(now, b[1]) if b is not None else now


def answer(name: str, now: pd.Timestamp) -> tuple[str, pd.DataFrame, pd.Timestamp | None]:
    if name == "FLOW_TODAY":
        from quant_lab import live_flow as fl
        return fl.render(fl.collect(now))["text"] + "\n", pd.DataFrame(), cutoff(now)
    if name == "BIG_ORDERS":
        import live_feed
        return live_feed.orders(now), pd.DataFrame(), now
    return stock(name, now)


class Desk:
    """接单：每轮先拉私库，再处理请求。"""

    def __init__(self, folder: Path, save):
        self.folder, self.save, self.done = folder, save, []
        self.box = folder / ANSWER
        self.box.mkdir(parents=True, exist_ok=True)
        (folder / "query/README.md").write_text(README, encoding="utf-8")
        self.clean(pd.Timestamp.now(tz=ad.NY))

    def clean(self, now: pd.Timestamp) -> None:
        """删掉没有编号的旧结果和 3 天前的结果，免得被当成最新。"""
        for p in self.box.glob("*.md"):
            m = re.search(r"^(?:完成时间|开始向 Alpaca 取数)：(\S+ \S+)", p.read_text(encoding="utf-8"), re.M)
            if target(p.stem) is None or not m or now - pd.Timestamp(m.group(1), tz=ad.NY) > pd.Timedelta(days=KEEP_DAYS):
                p.unlink()
        for p in self.box.glob("*_kline.csv"):
            if not (self.box / f"{p.name.removesuffix('_kline.csv')}.md").exists():
                p.unlink()

    def write(self, rid: str, text: str) -> None:
        (self.box / f"{rid}.md").write_text(text, encoding="utf-8")

    def refuse(self, rid: str, why: str) -> None:
        now = pd.Timestamp.now(tz=ad.NY)
        print("点查：请求没有处理（文件名不对或编号重复）", flush=True)
        text = f"# 请求没有处理\n\n状态：失败\n时间：{now.strftime(STAMP)} ET\n\n{why}\n请用 `query/ask/chatgpt-{now:%Y%m%d-%H%M%S}-NVDA.txt` 这样的名字，每次用新的时间。\n"
        (self.box / "ERROR.md").write_text(text, encoding="utf-8")
        if re.fullmatch(SYMBOL, rid.upper()):  # 只写了代码：同名的旧结果也换成提示，免得被误读
            self.write(rid.upper(), text)

    def round(self) -> int:
        git(self.folder, "pull", "-q", "--rebase")
        self.done = [t for t in self.done if time.time() - t < 3600]
        n, jobs = 0, []
        for path, rid in pending(self.folder):
            name = target(rid)
            if name is None or (self.box / f"{rid}.md").exists():
                path.unlink()
                self.refuse(rid, "文件名里没有请求编号。" if name is None else "这个请求编号已经用过了。")
                n += 1
            elif len(jobs) < PER_ROUND and len(self.done) < PER_HOUR:
                self.done.append(time.time())
                asked, taken = asked_at(self.folder, path), pd.Timestamp.now(tz=ad.NY)
                path.unlink()
                jobs.append((rid, name, asked))
                self.write(rid, head(rid, "处理中", asked, taken))
        if n or jobs:
            self._push()  # 先告诉对方已接单
        for rid, name, asked in jobs:
            taken = pd.Timestamp.now(tz=ad.NY)
            try:
                text, k, at = answer(name, taken)
                state = "完成"
                if len(k):
                    k.to_csv(self.box / f"{rid}_kline.csv", index=False)
                elif name not in SPECIAL:
                    state = "失败"
            except Exception as e:  # noqa: BLE001  日志公开，只写错误类型
                state, text, at = "失败", f"取数失败（{type(e).__name__}），请用新编号再查一次。\n", None
                print("点查失败：", type(e).__name__, flush=True)
            done = pd.Timestamp.now(tz=ad.NY)
            self.write(rid, head(rid, state, asked, taken, at, done) + "\n" + text)
            print(f"点查：{state} 1 个，用时 {(done - taken).total_seconds():.0f} 秒", flush=True)
            n += 1
            self._push()  # 查完一个就写回，不等其他的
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
