"""交易所大单买卖额，按成交时的买卖价判断（用户 2026-12-24：主力图改用更准的方法）。存私库 sqrc-data/exchange_flow/ 和 level_touch/。

- 每笔成交对照成交前最近一条 SIP 买卖价：靠近卖价算主动买，靠近买价算主动卖，正好在中间才看价格涨跌；没有有效报价的不算。
- exchange_flow/<日期>.csv：单笔 ≥20 万的买额、卖额、分不出。原来只看涨跌；12-24 抽样 10 只 × 6 天，两种方法按金额约 82% 相同，净买净卖约 77% 的日子相同。
- level_touch/<日期>.csv：当天碰到的支撑、压力区（只用前一天为止的日线画），在区内成交里主动买占多少。
只含开盘到收盘的交易所成交，不含场外、收盘竞价和特殊条件码。只读行情，不碰账户；日志公开，只写只数。
python scripts/exchange_flow_store.py <私库目录> [日期或 起:止]
"""
from __future__ import annotations

import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
import main_force_chart as mf
import stock_card as sc

from quant_lab import alpaca_data as ad
from quant_lab import sip_sessions as ss
from quant_lab.darkpool_direction import quotes

BIG, STEP, BEFORE = 200_000, pd.Timedelta(minutes=15), pd.Timedelta(seconds=30)
FLOW = ["日期", "代码", "大单买额", "大单卖额", "大单分不出", "笔数"]
TOUCH = ["日期", "代码", "类型", "下沿", "上沿", "区内占比", "主动买占比", "大单净额", "收盘"]
README = """# {title}（自动更新，只读）

{body}
买卖按成交价靠近当时的买价还是卖价推断，不是交易所给的。不是买卖信号；不能公开或转发。
"""


def quote_side(t: pd.DataFrame, q: pd.DataFrame) -> np.ndarray:
    """每笔成交：1 主动买、-1 主动卖、0 分不出。t 要有 price 和涨跌法的 side，q 是 bid、ask，都按时间排好。"""
    if t.empty or q.empty:
        return np.zeros(len(t), dtype=int)
    q = q[~q.index.duplicated(keep="last")]
    left = pd.DataFrame({"t": t.index.as_unit("ns"), "price": t["price"].to_numpy(float), "tick": t["side"].to_numpy(int)})
    right = pd.DataFrame({"t": q.index.as_unit("ns"), "bid": q["bid"].to_numpy(float), "ask": q["ask"].to_numpy(float)})
    m = pd.merge_asof(left, right, on="t", allow_exact_matches=False)
    ok, mid = (m["bid"] > 0) & (m["ask"] > m["bid"]), (m["bid"] + m["ask"]) / 2
    side = np.where((m["price"] - mid).abs() < 1e-6, m["tick"], np.sign(m["price"] - mid))
    return np.where(ok, side, 0).astype(int)


def signed(symbol: str, bounds) -> pd.DataFrame:
    """一天的交易所成交，附方向。报价很多，一次只取 15 分钟。"""
    t = ss.session_trades(symbol, bounds)
    t = t[t["direction_eligible"] & ~t["off_exchange"]].sort_index(kind="stable")
    out, at = [], bounds[0]
    while at < bounds[1]:
        part = t[(t.index >= at) & (t.index < at + STEP)]
        if len(part):
            out.append(part.assign(qs=quote_side(part, quotes(symbol, at - BEFORE, min(at + STEP, bounds[1])))))
        at += STEP
    return pd.concat(out) if out else t.assign(qs=0)


def flow_row(day: str, symbol: str, t: pd.DataFrame) -> list:
    b = t[t["dollars"] >= BIG]
    return [day, symbol, *(round(float(b.loc[b["qs"] == k, "dollars"].sum())) for k in (1, -1, 0)), len(b)]


def touch_rows(day: str, symbol: str, t: pd.DataFrame, d: pd.DataFrame) -> list[list]:
    """d = 日线；只用 day 之前的来画支撑压力，免得偷看当天。"""
    before = d[d.index < pd.Timestamp(day)]
    if t.empty or len(before) < 30:
        return []
    found, whole = [], float(t["dollars"].sum())
    for z in sc.zones(before, float(sc.adx(before)["ATR"].iloc[-1]), sc.avwap(before, sc.anchor(before))):
        x = t[(t["price"] >= z["low"]) & (t["price"] <= z["high"])]
        known = x[x["qs"] != 0]
        if len(known):
            big = x[x["dollars"] >= BIG]
            found.append([day, symbol, z["kind"], round(z["low"], 2), round(z["high"], 2), round(float(x["dollars"].sum()) / whole, 4),
                          round(float(known.loc[known["qs"] == 1, "dollars"].sum() / known["dollars"].sum()), 4), round(float((big["qs"] * big["dollars"]).sum())), float(t["price"].iloc[-1])])
    return found


def one_day(folder: Path, day: str, bounds, daily: dict[str, pd.DataFrame], names: list[str]) -> int:
    def work(s):
        try:
            t = signed(s, bounds)
            if t.empty:
                raise ValueError("没有成交")
            return flow_row(day, s, t), touch_rows(day, s, t, daily.get(s, pd.DataFrame()))
        except Exception as exc:  # noqa: BLE001
            print(f"有一只失败：{ss.fetch_error(exc)}")
            return None
    with ThreadPoolExecutor(4) as pool:
        got = [x for x in pool.map(work, names) if x]
    if not got:
        return 1
    for box, cols, rows, title, body in (("exchange_flow", FLOW, [x[0] for x in got], "交易所大单买卖额", "单笔 ≥20 万美元，开盘到收盘，单位美元。"),
                                         ("level_touch", TOUCH, [r for x in got for r in x[1]], "碰到支撑压力时谁在买", "主动买占比 = 价格在这个区内时，主动买的成交额占多少；区内占比 = 当天交易所成交额里有多少在这个区内。")):
        (folder / box).mkdir(parents=True, exist_ok=True)
        (folder / box / "README.md").write_text(README.format(title=title, body=body), encoding="utf-8")
        pd.DataFrame(rows, columns=cols).to_csv(folder / box / f"{day}.csv", index=False)
    print(f"{day}：{len(got)} 只，失败 {len(names) - len(got)} 只")
    return 0 if len(got) == len(names) else 1


def main(argv: list[str]) -> int:
    folder, names = Path(argv[0]), mf.watch()
    asked = argv[1] if len(argv) > 1 else ""
    now = pd.Timestamp.now(tz=ad.NY)
    first, _, last = (asked or str(now.date())).partition(":")
    days = {str(d)[:10]: b for d, b in ss.session_schedule(first, last or first).items() if now >= b[1] + pd.Timedelta(minutes=20)}
    if not asked:  # 定时跑：已经存齐的不重做
        days = {d: b for d, b in days.items() if not (p := folder / "exchange_flow" / f"{d}.csv").is_file() or len(pd.read_csv(p)) < len(names)}
    if not days:
        print("没有要做的日子")
        return 0
    start = pd.Timestamp(min(days), tz=ad.NY) - pd.Timedelta(days=450)
    bars = ad.bars(names, start, pd.Timestamp(max(days), tz=ad.NY) + pd.Timedelta(days=1), adjustment="split")
    daily = {s: b[["Open", "High", "Low", "Close", "Volume"]].set_axis(pd.to_datetime([str(x)[:10] for x in b.index])) for s, b in bars.items() if len(b)}
    return max([one_day(folder, d, b, daily, names) for d, b in sorted(days.items())])


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
