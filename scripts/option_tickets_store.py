"""期权完整单子存进私库 sqrc-data/option_tickets/<日期>.csv 和 .md（用户 2026-12-24：每张单子必须详细记录）。

- 由当天的 option_trades/<日期>.csv（≥20 万逐笔，含盘中录到的买卖价）合成：同一时刻的几条腿合成一张单，写出组合名称、标注和每条腿。
- 整张单合计 ≥100 万美元才记；没有组合的写 BUY CALL / SELL PUT 等。
- 现价是成交那一分钟之前的股价；SPX、NDX 用 ETF 换算，是近似值。Prev OI 是之前最近一次的未平仓量。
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

MIN, TOP = 1_000_000, 150  # 合计金额门槛；md 里最多列几张
SIDE = {"看多": "bull", "看空": "bear", "中间": "mid"}
COLS = ["日期", "时间", "代码", "单子", "标注", "合计金额", "现价", "腿数", "合约", "完整单子"]
README = """# 期权完整单子（自动更新，只读）

- `<日期>.csv`：合计 ≥ 100 万美元的每一张单，组合的几条腿已合成一张。`<日期>.md`：金额最大的单子，方便直接看。
- 🟢 BUY CALL、SELL PUT；🔴 SELL CALL、BUY PUT；⚪ 分不出买卖。买卖由成交价和当时报价推断。
- 组合的金额是各条腿相加，不是实际付出的钱；UNCLEAR = 分不清，NEUTRAL = 不赌涨跌。
- 可能是平仓、对冲或换仓，要等 OI（option_oi/）才知道。不是买卖信号；不能公开或转发。
"""


def rows(d: pd.DataFrame, day: str, spot, oi: dict[str, float]) -> list[dict]:
    """d = option_trades 的一天；spot(代码, 时间) → 现价或 None（没有现价的不记，另外计数）。"""
    trades = [{"ticker": x["代码"], "ns": int(pd.Timestamp(f"{day} {x['时间']}").value), "time": x["时间"], "symbol": x["合约"], "size": x["张数"],
               "money": float(x["成交额"]), "multi": x["组合单"] == "是", "side": SIDE.get(x["推断方向"], "unk")} for x in d.to_dict("records")]
    info = {x["合约"]: {"oi": oi.get(x["合约"]), "volume": v if pd.notna(v := x.get("当日总量")) else None} for x in d.to_dict("records")}
    how = {(x["合约"], x["时间"]): x["成交方式"] for x in d.to_dict("records") if isinstance(x.get("成交方式"), str) and x["成交方式"]}
    quotes = {(x["合约"], x["时间"]): (x["买价"], x["卖价"]) for x in d.to_dict("records") if pd.notna(x["买价"]) and pd.notna(x["卖价"])}
    out, orders = [], cn.group(trades)
    cn.mark_repeats(orders)
    for r in orders:
        if r["money"] < MIN or not (here := spot(r["ticker"], r["time"])):
            continue
        own = {x["symbol"]: {**info[x["symbol"]], **(dict(zip(("bid", "ask"), quotes[x["symbol"], r["time"]], strict=True)) if (x["symbol"], r["time"]) in quotes else {})}
               for x in r["legs"]}
        r["how"] = next((how[x["symbol"], r["time"]] for x in r["legs"] if (x["symbol"], r["time"]) in how), "")
        text = cn.ticket(r, here, date.fromisoformat(day), own)
        out.append(dict(zip(COLS, [day, r["time"], r["ticker"], r["name"], " | ".join(cn.tags(r, here, date.fromisoformat(day)) + [r[k] for k in ("how", "repeat") if r.get(k)]), round(r["money"]), round(here, 2),
                                   len(r["legs"]), " ".join(x["symbol"] for x in r["legs"]), text], strict=True)))
    return out


def spots(day: str, tickers: list[str]):
    bounds = next(iter(ss.session_schedule(day, day).values()))
    proxy = {t: lm.INDEX_PROXY.get(t, (t, 1.0)) for t in tickers}
    paths = {s: b["Close"] for s, b in ad.bars(sorted({p for p, _ in proxy.values()}), *bounds, timeframe="1Min", adjustment="raw", session=lm.session()).items() if len(b)}
    live = day == str(pd.Timestamp.now(tz=ad.NY).date())
    times = {t: (lm.index_ratio(t, day, float(paths[p].iloc[-1])) if live else rough) if t in lm.INDEX_PROXY else 1.0 for t, (p, rough) in proxy.items() if p in paths}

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
    d = pd.DataFrame(rows(trades, day, spots(day, sorted(trades["代码"].unique())), last_oi(folder, day)), columns=COLS)
    if d.empty:
        print("::error::没有合成出任何单子")
        return 1
    box = folder / "option_tickets"
    box.mkdir(parents=True, exist_ok=True)
    (box / "README.md").write_text(README, encoding="utf-8")
    d.sort_values(["代码", "时间"]).to_csv(box / f"{day}.csv", index=False)
    (box / f"{day}.md").write_text(report(d, day), encoding="utf-8")
    print(f"完整单子：{d['代码'].nunique()} 只，{len(d)} 张，其中组合 {int((d['腿数'] > 1).sum())} 张")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
