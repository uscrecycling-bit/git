"""Shared SQM published-result reader for downstream report consumers."""
from __future__ import annotations

from datetime import timedelta
import json
from pathlib import Path

import pandas as pd
import pandas_market_calendars as mcal


MISMATCH = "— 数据日期不符（不进正式名单）"
STALE_EXIT_DAYS = 10     # 自然日；停更更久的多半已停牌或退市，旧离场信号不再有意义


def stale_conclusions(board: pd.DataFrame, as_of) -> pd.Series:
    """日线没到当天的股票该显示什么：最近一根日线已有离场 / 减仓信号的，保留信号并写明数据日期，其余写日期不符。

    缺数据不等于没有风险，持有人仍要看到离场提醒；它不是当天的正式结论，也不给仓位。"""
    dates = pd.to_datetime(board["price_as_of"], errors="coerce")
    top = board.get("顶部结论", pd.Series("", index=board.index)).fillna("").astype(str)
    out = []
    for t, d in zip(top, dates):
        act = "🔴 离场" if t.startswith("🔴") else "🟠 减仓 1/3" if t.startswith("🟠") else None
        ok = act and pd.notna(d) and 0 < (pd.Timestamp(as_of).normalize() - d.normalize()).days <= STALE_EXIT_DAYS
        out.append(f"{act}·数据停在 {d:%m-%d}（顶部 / 派发，当天日线未到）" if ok else MISMATCH)
    return pd.Series(out, index=board.index)


def load_formal_results(path: Path) -> dict[str, dict]:
    """Read the latest published SQM CSV without inventing a fallback decision."""
    path = Path(path)
    if not path.is_file():
        return {}
    frame = pd.read_csv(path, dtype={"代码": str})
    required = {"代码", "price_as_of", "统一结论", "统一仓位", "正式状态"}
    missing = required - set(frame.columns)
    if missing:
        raise ValueError(f"SQM result is missing columns: {sorted(missing)}")
    frame = frame.copy()
    frame["代码"] = frame["代码"].astype(str).str.strip().str.upper().str.replace(".", "-", regex=False)
    if frame["代码"].duplicated().any():
        raise ValueError("SQM result contains duplicate ticker rows")
    parsed = pd.to_datetime(frame["price_as_of"], errors="coerce")
    result = {}
    for (_, row), stamp in zip(frame.iterrows(), parsed):
        position = pd.to_numeric(row["统一仓位"], errors="coerce")
        result[row["代码"]] = {"as_of": None if pd.isna(stamp) else stamp.date().isoformat(),
                               "conclusion": None if pd.isna(row["统一结论"]) else str(row["统一结论"]),
                               "position": float(position) if pd.notna(position) else 0.0,
                               "source_status": str(row["正式状态"]).strip()}
    return result


def latest_exchange_session(as_of) -> str:
    """Latest NYSE session on or before the requested calendar date."""
    day = pd.Timestamp(as_of).date()
    calendar = mcal.get_calendar("NYSE")
    schedule = calendar.valid_days(start_date=day - timedelta(days=14), end_date=day)
    if schedule.empty:
        raise ValueError(f"no NYSE session found on or before {day}")
    return pd.Timestamp(schedule[-1]).date().isoformat()


def expected_completed_session(now=None) -> str:
    """Expected latest completed NYSE session, respecting early closes and holidays."""
    stamp = pd.Timestamp.now(tz="America/New_York") if now is None else pd.Timestamp(now)
    stamp = stamp.tz_localize("America/New_York") if stamp.tzinfo is None else stamp.tz_convert("America/New_York")
    calendar = mcal.get_calendar("NYSE")
    day = stamp.date()
    schedule = calendar.schedule(start_date=day - timedelta(days=14), end_date=day)
    now_utc = stamp.tz_convert("UTC")
    completed = [idx for idx, row in schedule.iterrows()
                 if pd.Timestamp(row["market_close"]) <= now_utc]
    if not completed:
        prior = calendar.valid_days(start_date=day - timedelta(days=30), end_date=day - timedelta(days=1))
        if prior.empty:
            raise ValueError(f"no completed NYSE session found before {day}")
        return pd.Timestamp(prior[-1]).date().isoformat()
    return pd.Timestamp(completed[-1]).date().isoformat()


def formal_sqm_result(root: Path, ticker: str, as_of) -> dict:
    """Read the sole published SQM decision for downstream reports and interfaces."""
    results = load_formal_results(Path(root) / "data" / "resonance_board.csv")
    return current_result(results, ticker, as_of)


def current_result(results: dict[str, dict], ticker: str, as_of) -> dict:
    """Return a formal result only when its source bar matches the expected NYSE session."""
    item = results.get(str(ticker).strip().upper().replace(".", "-"))
    expected = latest_exchange_session(as_of)
    if item is None:
        return {"status": "missing", "as_of": None, "conclusion": None, "position": 0.0}
    if item.get("as_of") != expected or item.get("source_status", "current") != "current" or not item.get("conclusion"):
        stale = {"status": "stale", "as_of": item.get("as_of"), "conclusion": None, "position": 0.0}
        last = str(item.get("conclusion") or "")
        gap = (pd.Timestamp(expected) - pd.Timestamp(item["as_of"])).days if item.get("as_of") else None
        if last.startswith(("🔴", "🟠")) and gap is not None and 0 < gap <= STALE_EXIT_DAYS:
            stale["last_exit"] = last            # 过期的离场信号只作提醒，不算正式结论
        return stale
    return {"status": "current", **item}


def format_formal_sqm(root: Path, ticker: str, as_of) -> str:
    """Render the shared formal SQM result without re-scoring or filling missing data."""
    result = formal_sqm_result(root, ticker, as_of)
    if result["status"] != "current":
        return f"SQM 正式结论：数据缺失或未更新至预期 NYSE 交易日（{latest_exchange_session(as_of)}），不进正式名单。" + (
            f"⚠️ 最近一次离场信号仍需留意（{result['as_of']}）：{result['last_exit']}。" if result.get("last_exit") else "")
    return (f"SQM 正式结论（{result['as_of']}）：{result['conclusion']}；"
            f"正式仓位 {result['position']:.1%}。来源：共振榜 SQM 发布结果。")



def shared_analysis_result(root: Path, ticker: str, as_of) -> dict:
    """Read the canonical V3 analysis bundle published in docs/sixa.json, fail closed if stale."""
    expected = latest_exchange_session(as_of)
    path = Path(root) / "docs" / "sixa.json"
    symbol = str(ticker).strip().upper().replace(".", "-")
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
        item = payload.get("instruments", {}).get(symbol, {}).get("analysis")
    except (OSError, ValueError, TypeError):
        item = None
    if not isinstance(item, dict):
        return {"status": "missing", "as_of": None, "domains": {}}
    if item.get("as_of") != expected or item.get("status") != "current":
        return {"status": "stale", "as_of": item.get("as_of"), "domains": {}}
    domains = item.get("domains")
    if not isinstance(domains, dict) or not domains:
        return {"status": "missing", "as_of": item.get("as_of"), "domains": {}}
    return {"status": "current", "as_of": item["as_of"], "domains": domains}


def format_shared_analysis(root: Path, ticker: str, as_of) -> str:
    """Render the canonical ten-domain observations without introducing a second analysis."""
    result = shared_analysis_result(root, ticker, as_of)
    if result["status"] != "current":
        return f"V3 十域观察：数据缺失或未更新至预期 NYSE 交易日（{latest_exchange_session(as_of)}），不显示过期分析。"
    domains = result["domains"]
    rows = ["V3 十域观察（零票；非正式权重）："]
    for domain, item in domains.items():
        direction = item.get("direction", "unavailable")
        score = item.get("score")
        score_text = "分数不可用" if score is None else f"观察分 {score}"
        rows.append(f"- {item.get('domain_zh') or domain}：{direction}；{score_text}；"
                    f"数据状态 {item.get('data_quality_status') or 'unknown'}")
    return f"截至 {result['as_of']}\n" + "\n".join(rows)
