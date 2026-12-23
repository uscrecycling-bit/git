"""把盘中最新数据存进私库 sqrc-data/live/，让 Muse、ChatGPT、Grok 等都能读到同一份（用户 2026-12-23）。

- latest.csv：每 5 分钟，重点股现价、涨跌、成交量是平时几倍、离均线多远
- query/：AI 点查单只股票，见 scripts/ai_query.py
- big_orders.md：每 30 分钟，开盘至今的场外大单和期权大单（与 Claude 的盘中监控同一套算法）
只读行情，不碰账户、不发 Discord；日志公开，只写条数。不是付费档就不跑。

python scripts/live_feed.py --dir private --minutes 335"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
import ai_query  # noqa: E402
import alpaca_plan  # noqa: E402
import price_watch as pw  # noqa: E402
from quant_lab import alpaca_data as ad  # noqa: E402

EXTRA = ["AVGO", "ANT"]
PRICE_EVERY, ORDERS_EVERY = 300, 1800
AFTER = pd.Timedelta(hours=4)  # 收盘后继续接点查 4 小时（盘后交易时段）
README = """# 盘中最新数据（自动更新，只读）

| 文件 | 内容 | 更新 |
|---|---|---|
| `latest.csv` | 重点股现价、涨跌、成交量倍数、离均线距离 | 交易时段每 5 分钟 |
| `big_orders.md` | 开盘至今的场外大单、期权大单 | 交易时段每 30 分钟 |

- 先看“更新时间”（美东）。和现在差超过 10 分钟，就说明数据过期，不要当成现价。
- 均线算到昨天收盘为止，不含今天。
- “最后成交”是那只股票最近一笔成交的时间。
- 大单的买卖方向是推断的；场外成交含券商内部撮合；期权大单分不出买还是卖。
- 只描述行情，不是买卖信号。原始数字不要发到公开的地方。
"""


def base(symbols: list[str], day: pd.Timestamp) -> dict[str, dict]:
    """用昨天为止的日线算昨收和均线；历史不够就留空。"""
    out = {}
    for s, d in ad.bars(symbols, day - pd.Timedelta(days=310), day, timeframe="1Day", adjustment="split").items():
        c = d.loc[d.index.normalize() < day, "Close"]
        if len(c):
            out[s] = {"昨收": float(c.iloc[-1])} | {f"{n}日线": float(c.tail(n).mean()) if len(c) >= n else None for n in (20, 50, 200)}
    return out


def table(snap: dict, ref: dict[str, dict], usual: dict[str, pd.Series], now: pd.Timestamp) -> pd.DataFrame:
    rows = []
    for s, x in snap.items():
        t, b = (x or {}).get("latestTrade") or {}, (x or {}).get("dailyBar") or {}
        r = ref.get(s)
        if not t.get("p") or not r:
            continue
        at = pd.Timestamp(t["t"]).tz_convert(ad.NY)
        today = bool(b.get("t")) and pd.Timestamp(b["t"]).tz_convert(ad.NY).date() == now.date()
        px, vol = float(t["p"]), float(b["v"]) if today else None
        cut = (now - pd.Timedelta(minutes=5)).strftime("%H:%M")
        norm = sum(float(v) for k, v in usual[s].items() if k < cut) if s in usual else 0.0
        far = {f"离{n}日线%": round((px / r[f"{n}日线"] - 1) * 100, 1) if r.get(f"{n}日线") else None for n in (20, 50, 200)}
        rows.append({"代码": s, "现价": px, "涨跌%": round((px / r["昨收"] - 1) * 100, 2), "昨收": round(r["昨收"], 2),
                     "今日高": b.get("h") if today else None, "今日低": b.get("l") if today else None, "成交量": vol,
                     "量是平时几倍": round(vol / norm, 2) if vol and norm else None, **far,
                     "最后成交": at.strftime("%m-%d %H:%M:%S"), "更新时间": now.strftime("%Y-%m-%d %H:%M:%S")})
    return pd.DataFrame(rows)


def orders(now: pd.Timestamp) -> str:
    import alpaca_live_monitor as am

    got = am.lm.render(am.lm.collect(now, am.names(), True))
    return f"# 盘中大单\n\n更新时间：{now:%Y-%m-%d %H:%M} ET（每 30 分钟）\n\n```\n{got['text']}\n```\n"


def save(folder: Path) -> bool:
    def git(*a: str) -> bool:
        return subprocess.run(["git", "-C", str(folder), *a], capture_output=True).returncode == 0

    for part in ("live", "query"):
        git("add", "-A", "--sparse", part)
    if git("diff", "--cached", "--quiet"):
        return True
    git("commit", "-qm", "盘中最新数据")
    for i in range(5):
        if git("pull", "-q", "--rebase") and git("push", "-q"):
            return True
        git("rebase", "--abort")
        time.sleep(3 * (i + 1))
    return False


def after_close(desk, close: pd.Timestamp, stop: float, relay: bool) -> int:
    """收盘后不再更新行情表，只接点查，到盘后时段结束。"""
    end = (close + AFTER).timestamp()
    print("收盘后：只接点查", flush=True)
    desk.wait(max(0.0, min(end, stop) - time.time()))
    pw.relay(relay and time.time() < end - 60)
    return 0


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", required=True)
    ap.add_argument("--minutes", type=float, default=0)
    a = ap.parse_args(argv)
    stop = time.time() + a.minutes * 60
    if alpaca_plan.detect() != "plus":
        print("不是付费档，不跑")
        pw.relay(False)
        return 0
    os.environ["APCA_REALTIME"] = "1"
    now = pd.Timestamp.now(tz=ad.NY)
    hours = pw.session(now)
    if hours is None or now >= hours[1] + AFTER:
        print("今天休市或盘后已结束")
        pw.relay(False)
        return 0
    open_, close = hours
    if now < open_:
        time.sleep(max(0.0, min((open_ - now).total_seconds() + 60, stop - time.time())))
    folder = Path(a.dir)
    live = folder / "live"
    live.mkdir(parents=True, exist_ok=True)
    (live / "README.md").write_text(README, encoding="utf-8")
    desk = ai_query.Desk(folder, save)
    if now >= close:
        return after_close(desk, close, stop, bool(a.minutes))
    symbols = list(dict.fromkeys(pw.focus() + EXTRA))
    ref = base(symbols, open_.normalize())
    try:
        usual = pw.usual_volume(symbols, open_.normalize())
    except Exception as e:  # noqa: BLE001
        usual = {}
        print("平时成交量取数失败：", type(e).__name__)
    ok = fails = 0
    next_orders = 0.0
    while True:
        now = pd.Timestamp.now(tz=ad.NY)
        try:
            snap = ad._get(f"{ad.BASE}/snapshots", {"symbols": ",".join(symbols), "feed": "sip"})
            d = table(snap, ref, usual, now)
            if d.empty:
                raise ValueError("没有行情")
            d.to_csv(live / "latest.csv", index=False)
            ok += 1
        except Exception as e:  # noqa: BLE001  日志公开，只写错误类型
            fails += 1
            print("价格取数失败：", type(e).__name__)
        last = now >= close
        if time.time() >= next_orders or last:
            try:
                (live / "big_orders.md").write_text(orders(now), encoding="utf-8")
                next_orders = time.time() + ORDERS_EVERY - 60
            except Exception as e:  # noqa: BLE001
                next_orders = time.time() + PRICE_EVERY
                fails += 1
                print("大单取数失败：", type(e).__name__)
        if not save(folder):
            fails += 1
            print("没有存进私库")
        print(f"{now:%H:%M} 已更新 {ok} 次，失败 {fails} 次", flush=True)
        if last or time.time() + PRICE_EVERY > stop:
            break
        desk.wait(max(1.0, PRICE_EVERY - time.time() % PRICE_EVERY + 5))
    if last:
        after_close(desk, close, stop, bool(a.minutes))
    else:
        pw.relay(bool(a.minutes))
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
