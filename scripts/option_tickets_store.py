"""期权完整单子存进私库 sqrc-data/option_tickets/<日期>.csv 和 .md（用户 2026-12-24：每张单子必须详细记录）。

- 由当天的 option_trades/<日期>.csv（≥20 万逐笔，含盘中录到的买卖价）和 option_market/<日期>.csv（名单以外 ≥100 万）合成：同一时刻的几条腿合成一张单，写出组合名称、标注和每条腿。
- 整张单合计达到分层门槛才记：个股 ≥25 万，指数 / ETF ≥100 万；没有组合的写 BUY CALL / SELL PUT 等。
- 现价是成交那一分钟之前的股价；SPX、NDX 由 ETF 换算，倍数用当天录到的看涨看跌报价算（收盘后也算得出）。Prev OI 是之前最近一次的未平仓量。
只读行情，不碰账户；日志公开，只写张数。python scripts/option_tickets_store.py <私库目录> [日期]
"""
from __future__ import annotations

import sys
from datetime import date
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT)]
from quant_lab import alpaca_data as ad
from quant_lab import live_monitor as lm
from quant_lab import option_combo_names as cn
from quant_lab import sip_sessions as ss

MIN, TOP = 1_000_000, 150  # 指数 / ETF 合计金额门槛；个股见 option_large_order_threshold；md 里最多列几张
SHARE = {"BRKB": "BRK.B", "BFB": "BF.B"}  # 期权代码 → 股票代码
CARRY = {"SPX": 0.026, "NDX": 0.031}  # 利率减股息，约数；只用来把远期价换回现价，一个月内影响不到 0.3%
SIDE = {"看多": "bull", "看空": "bear", "中间": "mid"}
COLS = ["日期", "时间", "代码", "单子", "标注", "合计金额", "现价", "腿数", "合约", "完整单子"]
README = """# 期权完整单子（自动更新，只读）

- `<日期>.csv`：达到分层门槛的每一张单（个股 ≥25 万，指数 / ETF ≥100 万），组合的几条腿已合成一张。`<日期>.md`：金额最大的单子，方便直接看。
- 🟢 BUY CALL、SELL PUT；🔴 SELL CALL、BUY PUT；⚪ 分不出买卖。买卖由成交价和当时报价推断。
- 组合的金额是各条腿相加，不是实际付出的钱；价差另写 Net debit / credit、保本和最多赚亏。价差和蝶式的方向看整张净价；UNCLEAR = 分不清，NEUTRAL = 不赌涨跌。
- 可能是平仓、对冲或换仓，要等 OI（option_oi/）才知道。不是买卖信号；不能公开或转发。
"""


def rows(d: pd.DataFrame, day: str, spot, oi: dict[str, float]) -> list[dict]:
    """d = option_trades 的一天；spot(代码, 时间) → 现价或 None（没有现价的照记，只是不写现价和价内价外）。"""
    trades = [{"ticker": x["代码"], "ns": int(pd.Timestamp(f"{day} {x['时间']}").value), "time": x["时间"], "symbol": x["合约"], "size": x["张数"],
               "money": float(x["成交额"]), "multi": x["组合单"] == "是", "side": SIDE.get(x["推断方向"], "unk"), "bid": x["买价"], "ask": x["卖价"]} for x in d.to_dict("records")]
    info = {x["合约"]: {"oi": oi.get(x["合约"]), "volume": v if pd.notna(v := x.get("当日总量")) else None} for x in d.to_dict("records")}
    how = {(x["合约"], x["时间"]): x["成交方式"] for x in d.to_dict("records") if isinstance(x.get("成交方式"), str) and x["成交方式"]}
    quotes = {(x["合约"], x["时间"]): (x["买价"], x["卖价"]) for x in d.to_dict("records") if pd.notna(x["买价"]) and pd.notna(x["卖价"])}
    out, orders = [], cn.group(trades)
    cn.mark_repeats(orders)
    for r in orders:
        if r["money"] < lm.option_large_order_threshold(r["ticker"]):
            continue
        here = spot(r["ticker"], r["time"])
        own = {x["symbol"]: {**info[x["symbol"]], **(dict(zip(("bid", "ask"), quotes[x["symbol"], r["time"]], strict=True)) if (x["symbol"], r["time"]) in quotes else {})}
               for x in r["legs"]}
        r["how"] = next((how[x["symbol"], r["time"]] for x in r["legs"] if (x["symbol"], r["time"]) in how), "")
        text = cn.ticket(r, here, date.fromisoformat(day), own)
        out.append(dict(zip(COLS, [day, r["time"], r["ticker"], r["name"], " | ".join(cn.tags(r, here, date.fromisoformat(day)) + [r[k] for k in ("how", "repeat") if r.get(k)]), round(r["money"]), round(here, 2) if here else None,
                                   len(r["legs"]), " ".join(x["symbol"] for x in r["legs"]), text], strict=True)))
    return out


def minute_prices(names: list[str], bounds) -> dict[str, pd.Series]:
    """一起取；有一个代码不认识（例如 VIX 没有股票）整批会失败，就一个一个取，取不到的没有现价。"""
    def get(batch):
        return {s: b["Close"] for s, b in ad.bars(batch, *bounds, timeframe="1Min", adjustment="raw", session=lm.session()).items() if len(b)}
    try:
        return get(names)
    except Exception as exc:  # noqa: BLE001
        print("现价改成一个一个取：", ss.fetch_error(exc))
    out = {}
    for s in names:
        try:
            out |= get([s])
        except Exception:  # noqa: BLE001
            continue
    return out


def parity_ratio(ticker: str, d: pd.DataFrame, day: str, path: pd.Series) -> float | None:
    """指数 ÷ ETF 倍数：同到期、同行权价、一分钟内录到的一买一卖两个报价，指数 ≈ 行权价 + 看涨 − 看跌，再减去利息。最少 3 对，否则 None。"""
    x = d[(d["代码"] == ticker) & (d["买价"] > 0) & (d["卖价"] >= d["买价"])]
    x = x.assign(中=(x["买价"] + x["卖价"]) / 2, 点=pd.to_datetime(day + " " + x["时间"]), 天=(pd.to_datetime(x["到期"]) - pd.Timestamp(day)).dt.days)
    x = x.drop_duplicates(["时间", "合约"])
    m = x[x["类型"] == "看涨"].merge(x[x["类型"] == "看跌"], on=["到期", "行权价", "天"], suffixes=("c", "p"))
    m = m[(m["点c"] - m["点p"]).abs() <= pd.Timedelta(minutes=1)]
    for limit in (35, 120):  # 到期越近越准
        near = m[m["天"] <= limit]
        if len(near) >= 3:
            rough = lm.INDEX_PROXY[ticker][1]
            level = (near["行权价"] + near["中c"] - near["中p"]) * (1 - CARRY[ticker] * near["天"] / 365)
            etf = [lm.spot_at(path, t.tz_localize(ad.NY), float(path.iloc[-1])) for t in near["点c"]]
            ratio = float((level / etf).median())
            return ratio if abs(ratio / rough - 1) < 0.05 else None
    return None


def spots(day: str, tickers: list[str], trades: pd.DataFrame):
    bounds = next(iter(ss.session_schedule(day, day).values()))
    proxy = {t: lm.INDEX_PROXY.get(t, (SHARE.get(t, t), 1.0)) for t in tickers}
    paths = minute_prices(sorted({p for p, _ in proxy.values()}), bounds)
    live = day == str(pd.Timestamp.now(tz=ad.NY).date())
    times = {}
    for t, (p, rough) in proxy.items():
        if p in paths:
            times[t] = 1.0 if t not in lm.INDEX_PROXY else parity_ratio(t, trades, day, paths[p]) or (lm.index_ratio(t, day, float(paths[p].iloc[-1])) if live else rough)

    def at(ticker: str, clock: str):
        path = paths.get(proxy[ticker][0])
        return None if path is None else lm.spot_at(path, pd.Timestamp(f"{day} {clock}", tz=ad.NY), float(path.iloc[-1])) * times[ticker]
    return at


def last_oi(folder: Path, day: str) -> dict[str, float]:
    p = folder / "option_oi" / "history.csv"
    if not p.is_file():
        return {}
    h = pd.read_csv(p)
    return h[h["OI日期"] < day].sort_values("OI日期").groupby("合约")["OI"].last().to_dict()


def report(d: pd.DataFrame, day: str) -> str:
    top = d.sort_values("合计金额", ascending=False).head(TOP)
    body = "\n\n".join(f"```\n{x}\n```" for x in top["完整单子"])
    return f"# 期权完整单子 · {day}\n\n共 {len(d)} 张（合计 ≥100 万美元），下面是金额最大的 {len(top)} 张。买卖是推断，不构成投资建议。\n\n{body}\n"


def main(argv: list[str]) -> int:
    folder, day = Path(argv[0]), argv[1] if len(argv) > 1 and argv[1] else str(pd.Timestamp.now(tz=ad.NY).date())
    p = folder / "option_trades" / f"{day}.csv"
    if not p.is_file():
        print("这一天没有期权明细，不出单子")
        return 0
    trades = pd.read_csv(p)
    if (more := folder / "option_market" / f"{day}.csv").is_file():
        trades = pd.concat([trades, pd.read_csv(more)], ignore_index=True)
    d = pd.DataFrame(rows(trades, day, spots(day, sorted(trades["代码"].unique()), trades), last_oi(folder, day)), columns=COLS)
    box = folder / "option_tickets"
    prev = box / f"{day}.csv"
    if d.empty:
        if prev.is_file():
            print("这次没有合成出单子，保留已有完整单子")
            return 0
        print("::error::没有合成出任何单子")
        return 1
    d = d.drop_duplicates(["日期", "时间", "代码", "合约"], keep="last").sort_values(["代码", "时间"])
    box.mkdir(parents=True, exist_ok=True)
    (box / "README.md").write_text(README, encoding="utf-8")
    d.to_csv(prev, index=False)
    (box / f"{day}.md").write_text(report(d, day), encoding="utf-8")
    print(f"完整单子：{d['代码'].nunique()} 只，{len(d)} 张，其中组合 {int((d['腿数'] > 1).sum())} 张")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
