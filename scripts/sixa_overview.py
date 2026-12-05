"""Render the existing 6A V2 snapshot as a compact mobile-readable Markdown report."""
from __future__ import annotations

import math
from datetime import date
from pathlib import Path

from quant_lab import sixa

ROOT = Path(__file__).resolve().parents[1]


def percent(value, unit=1):
    return f"{value / unit:.0%}" if type(value) in (float, int) and math.isfinite(value) else "缺"


def price(value):
    return f"{value:.2f}" if type(value) in (float, int) and math.isfinite(value) else "缺"


def upcoming_events(market, instruments, cutoff):
    official = market.get("official_calendar") or {}
    events = [f"{name} {item['date'][5:]}" for name, item in official.items()
              if isinstance(item, dict) and isinstance(item.get("date"), str) and item["date"] >= cutoff]
    for symbol in ("NVDA", "TSLA", "AAPL", "MSFT", "GOOGL", "AMZN", "META"):
        ea = (instruments.get(symbol, {}).get("dimensions") or {}).get("EA") or {}
        info = (ea.get("metrics") or {}).get("Finnhub 下次财报") or {}
        ahead = info.get("days_to_earnings")
        if type(ahead) is int and 0 <= ahead <= 3:
            events.append(f"{symbol} {ahead}天后财报")
    return " · ".join(events[:4]) or "缺可核实日程"


def render(snapshot, w3):
    instruments, market = snapshot.get("instruments") or {}, snapshot.get("market") or {}
    cutoff = str(snapshot.get("last_allowed_close") or "")[:10]
    try:
        day = date.fromisoformat(cutoff) if snapshot.get("schema_version") == "2.0" else None
    except ValueError:
        day = None
    if day is None:
        return "# 6A V2 总览\n\n当期统一快照暂缺。\n"
    observed_date = str(snapshot.get("generated_at") or cutoff)[:10]
    if not sixa.current_day(w3.get("日期"), day, 7):
        w3 = {}
    probabilities = market.get("probabilities") or {}
    if not sixa.current_day(probabilities.get("as_of"), day, 7):
        probabilities = {}
    horizon = probabilities.get("horizon_sessions")
    probability_line = (f"{horizon}日 上涨 {percent(probabilities.get('up'))}、未上涨 "
                        f"{percent(probabilities.get('not_up'))}、期间跌超5% "
                        f"{percent(probabilities.get('down_over_5pct'))}") if horizon else "预测数据暂缺"

    def trade(name):
        row = instruments.get(name, {})
        return row if sixa.current_day(row.get("price_as_of"), day, 7) else {}

    spy = trade("SPY")
    name_count = sum(bool(row.get("formal_score")) for row in instruments.values())
    dix = market.get("dix") or {}
    dix_value = percent(dix.get("ratio")) if sixa.current_day(dix.get("as_of"), day, 7) else "缺"
    greed = market.get("fear_greed_v3") or {}
    greed_value = price(greed.get("score")) if sixa.current_day(greed.get("as_of"), day, 7) else "缺"
    breadth = market.get("breadth") or {}
    if not sixa.current_day(market.get("as_of"), day, 7):
        breadth = {}
    divergence = (breadth.get("背离") or {}).get("condition")
    breadth_value = percent(breadth.get("站上200日比例"))
    credit = market.get("credit") or {}
    spread = price(credit.get("spread_pct")) if sixa.current_day(credit.get("as_of"), day, 7) else "缺"
    puts = w3.get("ETF预警") or {}
    flag = puts.get("预警")
    risk = "触发" if flag is True else "未触发" if flag is False else "缺"
    picks = (w3.get("恐惧价值质量") or {}).get("名单")

    levels = []
    for ticker in ("SPY", "QQQ", "NVDA"):
        row = trade(ticker).get("key_levels") or {}
        marks = {}
        for key in ("support", "resistance"):
            candidates = row.get(key) or []
            marks[key] = price(candidates[0].get("price")) if candidates else "缺"
        if marks["support"] != "缺" or marks["resistance"] != "缺":
            levels.append(f"{ticker} {marks['support']}/{marks['resistance']}")

    return "\n".join([
        f"# 6A V2 总览 · {cutoff}", "",
        f"📐 **SPY** {probability_line}",
        f"✅ **FA** 正式价值评分 {name_count} 只 · 💭 **TA** SPY {price(spy.get('price'))}",
        f"💭 **MA** DIX {dix_value} · **SA** 大盘恐贪 {greed_value}",
        f"💭 **PA** 200日广度 {breadth_value}、信用利差 {spread}" + (f"、{divergence}" if divergence else ""),
        f"💭 **EA** {upcoming_events(market, instruments, observed_date)}",
        f"💭 **W3Data** 广度 {breadth_value} · ETF预警 {risk} · 恐惧价值质量 {len(picks) if isinstance(picks, list) else '缺'}",
        "**关键价位（支撑／阻力）** " + (" · ".join(levels) if levels else "数据暂缺"), "",
        "✅ 经验证评分 · 📐 概率估算 · 💭 观察",
    ]) + "\n"


def write_report(snapshot, root=ROOT):
    w3 = sixa.read_json(root / "data/w3data/latest.json")
    target = root / "shared/6A总览.md"
    draft = target.with_suffix(".tmp")
    draft.write_text(render(sixa.clean(snapshot), w3), encoding="utf-8")
    draft.replace(target)
