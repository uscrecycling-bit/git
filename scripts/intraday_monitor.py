"""盘中监测：大盘指数、恐慌指数、共享价位（shared/监测价位.csv）、自选股大幅波动。

每 15 分钟由 GitHub Actions 排程（美东盘前及交易时段），写 shared/盘中.md；
只有“新出现”的触发才推送 Discord（状态记在 shared/盘中状态.json，避免重复刷屏）。
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from urllib.error import URLError

import pandas as pd
from requests import RequestException

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from quant_lab import alpaca_data

INDICES = {"SPY": "标普500", "QQQ": "纳指100", "IWM": "罗素2000", "DIA": "道指"}
MAG7 = ["AAPL", "MSFT", "GOOGL", "AMZN", "META", "NVDA", "TSLA"]
MOVE_ALERT = 0.03  # 个股盘中涨跌超过 3% 提醒
BAR = pd.Timedelta(minutes=5)
MAX_AGE = pd.Timedelta(minutes=15)
SNAP_COLUMNS = ("代码", "VWAP", "现价", "昨收", "涨跌", "日内高", "日内低", "时间")


def snapshot(tickers: list[str], now: pd.Timestamp) -> pd.DataFrame:
    if not alpaca_data.has_keys():
        raise SystemExit("盘中监测需要 Alpaca SIP 授权。")
    day = pd.Timestamp(now.date(), tz=alpaca_data.NY)
    start = pd.Timestamp(f"{now.date()} 04:00", tz=alpaca_data.NY)
    cutoff = pd.Timestamp(alpaca_data._default_end()).tz_convert(alpaca_data.NY)
    if cutoff < start + BAR:
        return pd.DataFrame(columns=SNAP_COLUMNS).set_index("代码")
    minute = alpaca_data.bars(tickers, start, cutoff, timeframe="5Min", adjustment="split")
    daily = alpaca_data.bars(tickers, day - pd.Timedelta(days=10), day, timeframe="1Day", adjustment="split")
    return summarize(minute, daily, start, cutoff)


def summarize(minute: dict[str, pd.DataFrame], daily: dict[str, pd.DataFrame],
              start: pd.Timestamp, cutoff: pd.Timestamp) -> pd.DataFrame:
    rows = []
    for tk, bars in minute.items():
        bars = bars.sort_index()
        complete = bars.loc[(bars.index >= start) & (bars.index + BAR <= cutoff)].dropna(subset=["Close"])
        if complete.empty or tk not in daily:
            continue
        timestamp = complete.index[-1] + BAR
        if cutoff - timestamp > MAX_AGE:
            continue
        previous = daily[tk]["Close"].sort_index().loc[lambda s: s.index < start.normalize()].dropna()
        if previous.empty or previous.iloc[-1] <= 0:
            continue
        trades = complete.loc[complete["VWAP"].gt(0) & complete["Volume"].gt(0)]
        vwap = (trades["VWAP"] * trades["Volume"]).sum() / trades["Volume"].sum() if len(trades) else float("nan")
        close, previous_close = complete["Close"].iloc[-1], previous.iloc[-1]
        rows.append({"VWAP": vwap, "代码": tk, "现价": close, "昨收": previous_close,
                     "涨跌": close / previous_close - 1, "日内高": complete["High"].max(),
                     "日内低": complete["Low"].min(), "时间": timestamp})
    return pd.DataFrame(rows, columns=SNAP_COLUMNS).set_index("代码")


def vix_close(path: Path, today) -> str:
    if path.is_file():
        quotes = pd.read_csv(path).dropna(subset=["DATE", "VIX"])
        valid = quotes.loc[quotes["DATE"].lt(today.isoformat())].sort_values("DATE")
        if not valid.empty:
            row = valid.iloc[-1]
            return f"- VIX {row['VIX']:.2f}（Cboe 收盘，{row['DATE']}）"
    return "- VIX 上次收盘：数据缺失"


def main():
    from quant_lab.notify import send_discord

    levels = pd.read_csv(ROOT / "shared" / "监测价位.csv")
    wl = [line.split("#", 1)[0].strip() for line in (ROOT / "watchlist.txt").read_text(encoding="utf-8").splitlines()]
    wl = {ticker for ticker in wl if ticker}
    tks = sorted({tk for tk in set(INDICES) | set(levels["代码"]) | wl | set(MAG7) if not tk.startswith("^")})
    now = pd.Timestamp.now(tz=alpaca_data.NY)
    error = None
    try:
        snap = snapshot(tks, now)
    except RequestException as exc:
        snap = pd.DataFrame(columns=SNAP_COLUMNS).set_index("代码")
        error = type(exc).__name__
    t = now.strftime("%Y-%m-%d %H:%M")
    feed = "实时权限" if os.environ.get("APCA_REALTIME") == "1" else "延迟约 16 分钟"
    lines = [f"# 盘中监测 · 检查于 {t}（美东）", "",
             f"Alpaca SIP（{feed}），美东工作日每 15 分钟排程。"
             "行情时间为最后一根完整 5 分钟 K 线的结束时间，区间含盘前。"]
    if error:
        lines += ["", f"Alpaca SIP 取数失败（{error}），本次没有评估价位或异动。"]
    lines += ["", "## 大盘"]
    for tk, name in INDICES.items():
        if tk in snap.index:
            r = snap.loc[tk]
            lines.append(f"- {name} {tk}：{r['现价']:.2f}（{r['涨跌']:+.2%}，"
                         f"日内 {r['日内低']:.2f}–{r['日内高']:.2f}，行情 {r['时间']:%H:%M} 美东）")
        else:
            lines.append(f"- {name} {tk}：暂无新鲜 SIP 行情")
    lines.append(vix_close(ROOT / "data" / "macro" / "vol_family.csv", now.date()))

    alerts = {}
    lines += ["", "## 七大科技股", "| 代码 | 现价 | 涨跌 | 日内区间 | 相对今日VWAP | 行情（美东） |", "|---|---:|---:|---:|---:|---:|"]
    for tk in MAG7:
        if tk in snap.index:
            r = snap.loc[tk]
            vwap = f"{r['现价'] / r['VWAP'] - 1:+.1%}" if pd.notna(r["VWAP"]) else "—"
            lines.append(f"| {tk} | {r['现价']:.2f} | {r['涨跌']:+.2%} | {r['日内低']:.2f}–{r['日内高']:.2f} | {vwap} | {r['时间']:%H:%M} |")
        else:
            lines.append(f"| {tk} | 暂无新鲜行情 | — | — | — | — |")
    m7 = snap.loc[snap.index.intersection(MAG7), "涨跌"]
    if len(m7):
        lines.append(f"\n七大平均 {m7.mean():+.2%}；上涨 {int((m7 > 0).sum())} 只、下跌 {int((m7 < 0).sum())} 只")
    lines += ["", "## 关键价位"]
    for _, lv in levels.iterrows():
        tk = lv["代码"]
        if tk not in snap.index:
            continue
        r = snap.loc[tk]
        p, L = r["现价"], float(lv["价位"])
        if lv["方向"] == "上破":
            state = "已上破" if p > L else ("接近" if p > L * 0.99 else "未到")
            if r["日内高"] > L >= r["昨收"]:
                state = "已上破" if p > L else "盘中冲过又回落"
        else:
            state = "已跌破" if p < L else ("接近" if p < L * 1.01 else "未到")
            if r["日内低"] < L <= r["昨收"]:
                state = "已跌破" if p < L else "盘中跌破又收回"
        mark = "🔔 " if state in ("已上破", "已跌破", "盘中冲过又回落", "盘中跌破又收回") else ""
        line = f"- {mark}{tk} {lv['方向']} {L:g}：{p:.2f}（{p / L - 1:+.1%}，{r['时间']:%H:%M} 美东）{state}　{lv['说明']}"
        lines.append(line)
        if mark:
            alerts[f"{tk}|{lv['方向']}|{L:g}|{state}"] = line

    big = snap[(snap.index.isin(wl | set(MAG7))) & (snap["涨跌"].abs() >= MOVE_ALERT)].sort_values("涨跌")
    lines += ["", f"## 自选股大幅波动（≥{MOVE_ALERT:.0%}）"]
    if big.empty:
        lines.append("- 无" if len(snap) else "- 暂无新鲜行情，未检查触发。")
    for tk, r in big.iterrows():
        line = f"- {tk} {r['涨跌']:+.1%}（{r['现价']:.2f}）"
        lines.append(line)
        alerts[f"{tk}|move|{'up' if r['涨跌'] > 0 else 'down'}"] = line

    text = "\n".join(lines) + "\n"
    (ROOT / "shared" / "盘中.md").write_text(text, encoding="utf-8")
    print(text)

    state_f = ROOT / "shared" / "盘中状态.json"
    today = now.strftime("%Y-%m-%d")
    try:
        st = json.loads(state_f.read_text(encoding="utf-8"))
    except Exception:  # noqa: BLE001
        st = {}
    if st.get("day") not in (today, now.strftime("%m-%d")):
        st = {"day": today, "sent": []}
    st["day"] = today
    if os.environ.get("PRICE_WATCH_ON") == "1":        # 重点股价格监控正在运行：它负责提醒，这里只记下，避免同一件事发两遍
        focus = {x.strip().upper() for x in (ROOT / "focus.txt").read_text(encoding="utf-8").splitlines() if x.strip() and not x.startswith("#")}
        st["sent"] += [a for a in alerts if a.split("|")[0] in focus and a not in st["sent"]]
    new = [a for a in alerts if a not in st["sent"]]
    if new:
        msg = f"盘中提醒 {t}\n" + "\n".join(alerts[a] for a in new)
        try:
            if send_discord(msg[:1900], dry_run=not os.environ.get("DISCORD_WEBHOOK_URL")):
                st["sent"] += new
        except URLError as exc:
            print(f"已有通知渠道发送失败（{type(exc).__name__}），报告仍可发布。")
    state_f.write_text(json.dumps(st, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()
