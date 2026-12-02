"""盘中监测：大盘指数、恐慌指数、共享价位（shared/监测价位.csv）、自选股大幅波动。

每 30 分钟由 GitHub Actions 运行（美东交易时段），写 shared/盘中.md；
只有“新出现”的触发才推送 Discord（状态记在 shared/盘中状态.json，避免重复刷屏）。
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

INDICES = {"SPY": "标普500", "QQQ": "纳指100", "IWM": "罗素2000", "DIA": "道指", "^VIX": "VIX", "^VXN": "VXN"}
MAG7 = ["AAPL", "MSFT", "GOOGL", "AMZN", "META", "NVDA", "TSLA"]
MOVE_ALERT = 0.03  # 个股盘中涨跌超过 3% 提醒


def snapshot(tickers: list[str]) -> pd.DataFrame:
    import yfinance as yf

    d = yf.download(tickers, period="5d", interval="5m", prepost=False, auto_adjust=False, progress=False)
    daily = yf.download(tickers, period="5d", auto_adjust=False, progress=False)
    rows = []
    for tk in tickers:
        try:
            s = d["Close"][tk].dropna()
            prev = daily["Close"][tk].dropna()
        except Exception:  # noqa: BLE001
            continue
        if s.empty or len(prev) < 2:
            continue
        last_day = s.index[-1].date()
        prev_close = prev[prev.index.date < last_day].iloc[-1] if (prev.index.date < last_day).any() else prev.iloc[-2]
        today = s[s.index.date == last_day]
        try:
            v = d["Volume"][tk].reindex(today.index).fillna(0)
            vwap = float((today * v).sum() / v.sum()) if v.sum() > 0 else float("nan")
        except Exception:  # noqa: BLE001
            vwap = float("nan")
        rows.append({"VWAP": vwap, "代码": tk, "现价": float(s.iloc[-1]), "昨收": float(prev_close),
                     "涨跌": float(s.iloc[-1] / prev_close - 1),
                     "日内高": float(today.max()), "日内低": float(today.min()),
                     "时间": s.index[-1].tz_convert("America/New_York").strftime("%m-%d %H:%M") if s.index.tz else str(s.index[-1])})
    return pd.DataFrame(rows).set_index("代码")


def main():
    from quant_lab.notify import send_discord

    levels = pd.read_csv(ROOT / "shared" / "监测价位.csv")
    wl = [x.strip() for x in (ROOT / "watchlist.txt").read_text().split() if x.strip() and not x.startswith("#")]
    tks = sorted(set(INDICES) | set(levels["代码"]) | set(wl) | set(MAG7))
    snap = snapshot(tks)
    if snap.empty:
        print("取不到行情")
        return
    t = snap["时间"].max()
    lines = [f"# 盘中监测 · {t}（美东）", "", "（每 30 分钟自动更新；价位在 `监测价位.csv` 维护）", "", "## 大盘"]
    for tk, name in INDICES.items():
        if tk in snap.index:
            r = snap.loc[tk]
            lines.append(f"- {name} {tk.lstrip('^')}：{r['现价']:.2f}（{r['涨跌']:+.2%}，日内 {r['日内低']:.2f}–{r['日内高']:.2f}）")

    alerts = {}
    lines += ["", "## 七大科技股", "| 代码 | 现价 | 涨跌 | 日内区间 | 相对今日VWAP |", "|---|---:|---:|---|---:|"]
    for tk in MAG7:
        if tk in snap.index:
            r = snap.loc[tk]
            lines.append(f"| {tk} | {r['现价']:.2f} | {r['涨跌']:+.2%} | {r['日内低']:.2f}–{r['日内高']:.2f} | {r['现价'] / r['VWAP'] - 1:+.1%} |")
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
        line = f"- {mark}{tk} {lv['方向']} {L:g}：现价 {p:.2f}（{p / L - 1:+.1%}）{state}　{lv['说明']}"
        lines.append(line)
        if mark:
            alerts[f"{tk}|{lv['方向']}|{L:g}|{state}"] = line

    big = snap[(snap.index.isin(set(wl) | set(MAG7))) & (snap["涨跌"].abs() >= MOVE_ALERT)].sort_values("涨跌")
    lines += ["", f"## 自选股大幅波动（≥{MOVE_ALERT:.0%}）"]
    if big.empty:
        lines.append("- 无")
    for tk, r in big.iterrows():
        line = f"- {tk} {r['涨跌']:+.1%}（{r['现价']:.2f}）"
        lines.append(line)
        alerts[f"{tk}|move|{'up' if r['涨跌'] > 0 else 'down'}"] = line

    text = "\n".join(lines) + "\n"
    (ROOT / "shared" / "盘中.md").write_text(text, encoding="utf-8")
    print(text)

    state_f = ROOT / "shared" / "盘中状态.json"
    today = t[:5]
    try:
        st = json.loads(state_f.read_text())
    except Exception:  # noqa: BLE001
        st = {}
    if st.get("day") != today:
        st = {"day": today, "sent": []}
    new = [a for a in alerts if a not in st["sent"]]
    if new:
        msg = f"盘中提醒 {t}\n" + "\n".join(alerts[a] for a in new)
        send_discord(msg[:1900], dry_run=not os.environ.get("DISCORD_WEBHOOK_URL"))
        st["sent"] += new
    state_f.write_text(json.dumps(st, ensure_ascii=False))


if __name__ == "__main__":
    main()
