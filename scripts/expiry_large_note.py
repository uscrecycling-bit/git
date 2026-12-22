"""K1：到期日大单成因说明。

没有 Alpaca 授权时不拉取逐笔，也不编造时段、条件码或交易所分布。
仓库里的日频汇总可以对照，但那不是逐笔。
"""
from __future__ import annotations

import os
import sys
from datetime import date
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from quant_lab.option_expiry import monthly_option_expiry  # noqa: E402

NAMES = ("GOOGL", "SPY")


def recent_expiries(as_of: date, count: int = 3) -> list[date]:
    found = []
    year, month = as_of.year, as_of.month
    while len(found) < count and year > as_of.year - 3:
        day = monthly_option_expiry(year, month)
        if day is not None and day <= as_of:
            found.append(day)
        month -= 1
        if month == 0:
            year, month = year - 1, 12
    return list(reversed(found))


def _keys_present() -> bool:
    return bool(os.environ.get("APCA_API_KEY_ID") and os.environ.get("APCA_API_SECRET_KEY"))


def derived_rows(flow_dir: Path, symbol: str, days: list[date]) -> list[dict]:
    path = flow_dir / f"{symbol}.csv"
    if not path.exists():
        return [{"代码": symbol, "日期": day.isoformat(), "状态": "无日频文件"} for day in days]
    frame = pd.read_csv(path)
    frame["日期"] = pd.to_datetime(frame["日期"], errors="coerce")
    rows = []
    for day in days:
        hit = frame.loc[frame["日期"].dt.date == day]
        if hit.empty:
            rows.append({"代码": symbol, "日期": day.isoformat(), "状态": "这一天没有日频汇总"})
            continue
        row = hit.iloc[-1]
        turnover = pd.to_numeric(pd.Series([row.get("成交额")]), errors="coerce").iloc[0]
        auction = pd.to_numeric(pd.Series([row.get("收盘竞价额")]), errors="coerce").iloc[0]
        large = pd.to_numeric(pd.Series([row.get("大单净买")]), errors="coerce").iloc[0]
        rows.append({
            "代码": symbol,
            "日期": day.isoformat(),
            "状态": "日频汇总",
            "成交额": None if pd.isna(turnover) else float(turnover),
            "大单净买": None if pd.isna(large) else float(large),
            "收盘竞价额": None if pd.isna(auction) else float(auction),
            "竞价占成交额": None if pd.isna(auction) or pd.isna(turnover) or not turnover else float(auction / turnover),
        })
    return rows


def render(as_of: date, rows: list[dict], tape_available: bool) -> str:
    days = "、".join(day["日期"] for day in rows if day["代码"] == rows[0]["代码"]) if rows else "—"
    lines = [
        "# 到期日大单成因（2026-12）",
        "",
        f"核对日：{as_of.isoformat()}。标的：GOOGL、SPY。最近三个月度到期日：{days}。",
        "",
        "## 逐笔",
        "",
    ]
    if tape_available:
        lines.append("本环境有 Alpaca 授权标记，但本脚本仍不把逐笔写入仓库。")
    else:
        lines += [
            "当前环境没有 Alpaca 授权，所以没有拉取逐笔。",
            "没有逐笔，就不能写大单集中在哪个时段、哪个条件码、哪个交易所。这些格子留空，不补造。",
            "",
            "因此下面的过滤规则只是待逐笔验收的假设，还不能交给正式口径。",
        ]
    lines += [
        "",
        "## 建议的过滤规则（未用逐笔验收）",
        "",
        "1. 15:45 之后和收盘竞价单独列，不并进普通时段的大单净买。",
        "2. 已经记在条件剔除里的成交，不要再算进大单。",
        "3. 月度到期日先单列。在逐笔核对完成前，不把到期日的大单说成主力确认。",
        "",
        "## 日频汇总对照",
        "",
        "下表来自 data/flow 的派生日频，不是逐笔。竞价或条件码为空就留空。",
        "",
        "| 代码 | 日期 | 状态 | 大单净买 | 收盘竞价额 | 竞价占成交额 |",
        "|---|---|---|---:|---:|---:|",
    ]
    for row in rows:
        large = "—" if row.get("大单净买") is None else f"{row['大单净买'] / 1e8:.2f} 亿"
        auction = "—" if row.get("收盘竞价额") is None else f"{row['收盘竞价额'] / 1e8:.2f} 亿"
        share = "—" if row.get("竞价占成交额") is None else f"{row['竞价占成交额']:.2%}"
        lines.append(f"| {row['代码']} | {row['日期']} | {row['状态']} | {large} | {auction} | {share} |")
    lines += ["", "不构成投资建议。", ""]
    return "\n".join(lines)


def build(flow_dir: Path, as_of: date) -> str:
    days = recent_expiries(as_of)
    rows = []
    for symbol in NAMES:
        rows.extend(derived_rows(flow_dir, symbol, days))
    return render(as_of, rows, _keys_present())


def main() -> int:
    text = build(ROOT / "data/flow", date(2026, 12, 22))
    path = ROOT / "shared/分析报告/Grok/到期日大单成因-2026-12.md"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    print(f"[K1] {path.name} tape={_keys_present()}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
