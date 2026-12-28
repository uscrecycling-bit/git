"""期权大单的未平仓量（OI）跟踪（用户 2026-12-23：大单看 OI，机器先算好，人来看）。

python scripts/option_oi_track.py <私库目录> [--report [--last]]
- 收盘后（option-trades-store.yml）：记下大单合约当前的 OI，它是“前一个交易日收盘”的，就是底数。
- 早上（option-oi.yml，--report）：大单当天收盘的 OI 到齐后算变化（可能晚一两天），挑几笔发到用户自己的 Discord，并存私库 option_oi/。
- 只看单笔达到窗口门槛（个股 25 万；指数 / ETF 100 万）的合约；当天到期、深度价内的不看。
- 判断只是推断：OI 增加接近大单张数 = 多半新开仓；减少 = 多半平仓；其他 = 看不出来。观察用，0 票，不下单。
日志公开：只写合约数量，不写代码和数字。
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
from discord_message import chunks  # noqa: E402

from quant_lab import alpaca_data as ad  # noqa: E402
from quant_lab import alpaca_options as ao  # noqa: E402
from quant_lab import live_monitor as lm  # noqa: E402
from quant_lab import sip_sessions as ss  # noqa: E402

KEEP_DAYS, TOP, FOLLOW = 6, 6, 8  # 跟踪最近几个交易日的大单；每天列几笔；另列几笔后续
WATCH = ["SPY", "QQQ", "SPX", "IWM", "SMH"]  # 用户 2026-12-23：重点 5 只排最前，其他也跟踪
OPEN, CLOSE = 0.5, -0.3  # OI 变化 ÷ 当天大单张数
HIST = ["合约", "OI日期", "OI"]
README = """# 期权大单 OI 跟踪（自动更新，只读）

- `history.csv`：大单合约每天的未平仓量。OI日期 = 哪个交易日收盘的数，要晚一两天才有。来源：Alpaca。
- `<日期>.csv`：当天大单合约的 OI 变化和推断（新开仓 / 平仓 / 看不出）。
- OI 是整个合约的净变化，别人的成交也算在里面；组合单和对冲单不能当方向看。不是买卖信号，不能公开或转发。
"""


def day_contracts(d: pd.DataFrame, close: dict[str, float]) -> pd.DataFrame:
    """一天的逐笔大单 → 每个合约一行。"""
    floor = d["代码"].map(lm.option_large_order_threshold)
    d = d[(d["成交额"] >= floor) & (d["到期"] > d["日期"])].copy()
    spot = d["代码"].map(close)
    deep = (1 - d["行权价"] / spot).where(d["类型"].eq("看涨"), d["行权价"] / spot - 1)
    d = d[~(deep > lm.OPT_ITM)]
    d["组合张数"] = d["张数"].where(d["组合单"].eq("是"), 0)
    for w in ("看多", "看空"):
        d[w] = d["成交额"].where(d["推断方向"].eq(w), 0.0)
    g = d.groupby(["日期", "代码", "合约", "到期", "类型", "行权价"], as_index=False).agg(
        笔数=("张数", "size"), 大单张数=("张数", "sum"), 成交额=("成交额", "sum"), 组合张数=("组合张数", "sum"), 看多=("看多", "sum"), 看空=("看空", "sum"))
    g["组合"] = (g["组合张数"] >= 0.5 * g["大单张数"]).map({True: "是", False: ""})
    return g.drop(columns="组合张数")


def closes(day: str) -> dict[str, float]:
    names = {t: lm.INDEX_PROXY.get(t, (t, 1.0)) for t in lm.OPTIONS}
    got = ad.bars(sorted({p for p, _ in names.values()}), pd.Timestamp(day) - pd.Timedelta(days=7), pd.Timestamp(day) + pd.Timedelta(days=1), adjustment="raw", session=lm.session())
    last = {s: float(x.loc[x.index.strftime("%Y-%m-%d") <= day, "Close"].iloc[-1]) for s, x in got.items() if len(x)}
    return {t: last[p] * k for t, (p, k) in names.items() if p in last}


def fetch(symbols: dict[str, set[str]], today: str) -> pd.DataFrame:
    """{股票: 合约} → 当前公布的 OI。"""
    rows = []
    for ticker, want in symbols.items():
        for root in lm.ROOTS.get(ticker, (ticker,)):
            try:
                pages = ao._contract_pages(root, today, pd.Timestamp(today) + pd.Timedelta(days=1200), "active")
            except Exception as exc:  # 一只没读到不影响其他
                print(f"一个名单没读到：{ss.fetch_error(exc)}")
                continue
            for page in pages:
                rows += [[c["symbol"], c["open_interest_date"], float(c["open_interest"])] for c in page
                         if c["symbol"] in want and c.get("open_interest") is not None and c.get("open_interest_date")]
    return pd.DataFrame(rows, columns=HIST).drop_duplicates(["合约", "OI日期"])


def judge(change: float | None, size: float) -> str:
    if change is None or pd.isna(change) or not size:
        return "缺数据"
    r = change / size
    return "新开仓" if r >= OPEN else "平仓" if r <= CLOSE else "看不出"


def compare(day: pd.DataFrame, hist: pd.DataFrame) -> pd.DataFrame:
    """当天收盘 OI − 前一个交易日收盘 OI。"""
    if day.empty:
        return day.assign(前OI=None, 后OI=None, 变化=None, 推断="")
    d, now = day.copy(), day["日期"].iloc[0]
    after = hist[hist["OI日期"] == now].set_index("合约")["OI"]
    prior = hist[hist["OI日期"] < now].sort_values("OI日期").groupby("合约").tail(1)
    prior = prior[(pd.Timestamp(now) - pd.to_datetime(prior["OI日期"])).dt.days <= 5].set_index("合约")["OI"]
    d["前OI"], d["后OI"] = d["合约"].map(prior), d["合约"].map(after)
    d["变化"] = d["后OI"] - d["前OI"]
    d["推断"] = [judge(c, s) for c, s in zip(d["变化"], d["大单张数"], strict=True)]
    return d.sort_values("成交额", ascending=False)


def num(v: float) -> str:
    return f"{v / 1e4:.1f}万" if abs(v) >= 1e4 else f"{v:,.0f}"


def name(r) -> str:
    year = "" if r["到期"][:4] == r["日期"][:4] else r["到期"][2:4] + "年"
    return f"{r['代码']} {year}{int(r['到期'][5:7])}/{int(r['到期'][8:])} {r['行权价']:g}{r['类型']}"


def lean(r) -> str:
    if r["组合"] == "是":
        return "组合"
    return "🟢" if r["看多"] > r["看空"] else "🔴" if r["看空"] > r["看多"] else "❓"


def follow(past: list[pd.DataFrame], hist: pd.DataFrame, today: str) -> list[str]:
    """前几天判断为新开仓的，后来 OI 怎样了。"""
    out, seen = [], set()
    for d in past:
        for _, r in d[(d["推断"] == "新开仓")].iterrows():
            line = hist[(hist["合约"] == r["合约"]) & (hist["OI日期"] >= r["日期"])].sort_values("OI日期")
            if r["合约"] in seen or len(line) < 2 or line["OI日期"].iloc[-1] < today:
                continue
            seen.add(r["合约"])
            v = line["OI"].tolist()
            gone = (max(v) - v[-1]) / r["变化"] if r["变化"] else 0
            word = "⚠️ 在撤" if gone >= 0.5 else "继续加" if v[-1] > v[0] * 1.1 else "还在"
            out.append((r["代码"] in WATCH, r["成交额"], f"{name(r)}（{r['日期'][5:]}）OI {'→'.join(num(x) for x in v[-4:])} {word}"))
    return [t for *_, t in sorted(out, reverse=True)[:FOLLOW]]


def ticker_line(t: str, x: pd.DataFrame) -> str:
    n, new = x["推断"].value_counts(), x[x["推断"] == "新开仓"]
    by = "、".join(f"{w} {lm.money(new.loc[new['类型'] == w, '成交额'].sum())}" for w in ("看涨", "看跌") if (new["类型"] == w).any())
    return (f"{t}：新开 {n.get('新开仓', 0)}{f'（{by}）' if by else ''}，平仓 {n.get('平仓', 0)}，看不出 {n.get('看不出', 0)}"
            + (f"，缺数据 {n['缺数据']}" if n.get("缺数据") else ""))


def picks(d: pd.DataFrame, top: int) -> list[str]:
    new = d[d["推断"] == "新开仓"].copy()
    new["_"] = new["组合"].eq("是")  # 组合单排后面
    return [f"{lean(r)} {name(r)} {lm.money(r['成交额'])}｜大单 {num(r['大单张数'])} 张｜OI {num(r['前OI'])}→{num(r['后OI'])}"
            for _, r in new.sort_values(["_", "成交额"], ascending=[True, False]).head(top).iterrows()] or ["没有"]


def text(d: pd.DataFrame, later: list[str]) -> str:
    day, first = d["日期"].iloc[0], d["代码"].isin(WATCH)
    lines = [f"🔎 期权大单 OI 跟踪（{day[5:]} 的大单，OI 已更新）",
             f"结论：{len(d)} 个大单合约，多半新开仓 {(d['推断'] == '新开仓').sum()} 个、平仓 {(d['推断'] == '平仓').sum()} 个。", "", "【重点 5 只】"]
    lines += [ticker_line(t, d[d["代码"] == t]) if (d["代码"] == t).any() else f"{t}：没有大单" for t in WATCH]
    lines += ["", "钱大、OI 也跟着增加的：", *picks(d[first], TOP), "", "【其他股票】"]
    rest = d[~first]
    order = rest.groupby("代码")["成交额"].sum().sort_values(ascending=False).index
    lines += [ticker_line(t, rest[rest["代码"] == t]) for t in order] + ["", "钱大、OI 也跟着增加的：", *picks(rest, TOP)] if len(rest) else ["没有大单"]
    if later:
        lines += ["", "【前几天的，后来怎样】", *later]
    return "\n".join([*lines, "", "看图时问三件事：价格到了什么位置？OI 连续几天在加吗？到期前有没有财报？",
                      "🟢🔴 是当时的推断，❓ 是没录到报价；OI 是整个合约的净变化。💭 观察用，不构成投资建议。"])


def send(msg: str) -> bool:
    import requests

    url = os.environ.get("DISCORD_WEBHOOK_URL")
    if not url:
        print("没有设置 Discord")
        return False
    for part in chunks(msg):
        try:
            code = requests.post(url, json={"content": part, "username": "SQRC 报告", "allowed_mentions": {"parse": []}}, timeout=30).status_code
        except requests.RequestException as exc:
            print(f"Discord 失败 {type(exc).__name__}")
            return False
        if code >= 300:
            print(f"Discord 失败 HTTP {code}")
            return False
    return True


def ready(d: pd.DataFrame, hist: pd.DataFrame, today: str) -> float:
    """这一天的大单合约，有几成已经有当天收盘的 OI；已到期的查不到，不算。"""
    live = d[d["到期"] >= today]
    return float(live["合约"].isin(hist.loc[hist["OI日期"] == d["日期"].iloc[0], "合约"]).mean()) if len(live) else 0.0


def main(argv: list[str]) -> int:
    folder, report, last = Path(argv[0]), "--report" in argv, "--last" in argv
    box = folder / "option_oi"
    files = sorted((folder / "option_trades").glob("20*.csv"))[-KEEP_DAYS:]
    if not files:
        print("私库里还没有期权大单")
        return 0
    today = str(pd.Timestamp.now(tz=ad.NY).date())
    days = {f.stem: day_contracts(pd.read_csv(f), closes(f.stem)) for f in files}
    want: dict[str, set[str]] = {}
    for d in days.values():
        for t, c in zip(d["代码"], d["合约"], strict=True):
            want.setdefault(t, set()).add(c)
    got = fetch(want, today)
    box.mkdir(parents=True, exist_ok=True)
    (box / "README.md").write_text(README, encoding="utf-8")
    path = box / "history.csv"
    old = pd.read_csv(path) if path.is_file() else pd.DataFrame(columns=HIST)
    hist = (pd.concat([old, got]) if len(old) else got).drop_duplicates(["合约", "OI日期"], keep="last").sort_values(["合约", "OI日期"])
    hist.to_csv(path, index=False)
    newest = got["OI日期"].max() if len(got) else "无"
    print(f"大单合约 {sum(map(len, want.values()))} 个，读到 OI {got['合约'].nunique()} 个，最新 OI 日期 {newest}")
    if not report:
        return 0 if len(got) else 1
    # Alpaca 的 OI 可能晚一两天才到（2026-12-23 晚上还是 12-21 的），所以哪天的到齐了就报哪天的
    due = [day for day, d in days.items() if len(d) and not (box / f"{day}.csv").is_file() and ready(d, hist, today) >= 0.7]
    if not due:
        print("没有新到齐的 OI")
        if last and not any((box / f"{day}.csv").is_file() for day in list(days)[-3:]):
            send(f"🔎 OI 跟踪：Alpaca 的 OI 目前更新到 {newest}，还没到最近几天的大单，到齐了就发。")
        return 0
    for day in due:
        d = compare(days[day], hist)
        past = [pd.read_csv(p) for p in sorted(box.glob("20*.csv")) if p.stem < day][-KEEP_DAYS + 1:]
        if not send(text(d, follow(past[::-1], hist, day))):
            return 1  # 没发出去就不标记完成，下一次再试
        d.to_csv(box / f"{day}.csv", index=False)
        print("已发送")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
