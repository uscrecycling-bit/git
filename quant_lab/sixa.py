"""6A V2 data contract and evidence gate. No indicators are trained here."""
from __future__ import annotations

import json
import math
import re
from datetime import date, datetime
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
import pandas as pd

from quant_lab import signals

DIMENSIONS = {"FA": "基本面", "TA": "技术面", "MA": "主力资金", "SA": "市场情绪", "PA": "宏观环境", "EA": "事件驱动"}
FROZEN = {"ml_v3": "frozen", "legacy_6a_timing": "frozen", "p0_training": "paused"}
FORMAL_MODELS = {"价值因子": {"dimension": "FA", "horizon": "6–12 months", "evidence": "shared/研究/回测结果-2026-12-04.md"}}


def clean(value):
    if isinstance(value, dict):
        return {str(k): clean(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [clean(v) for v in value]
    if value is pd.NA or value is pd.NaT:
        return None
    if isinstance(value, np.generic):
        return clean(value.item())
    if isinstance(value, (date, datetime)):
        return value.isoformat()
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def read_json(path: Path):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def write_json(path: Path, payload: dict):
    encoded = json.dumps(clean(payload), ensure_ascii=False, allow_nan=False, indent=2) + "\n"
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False) as file:
        temporary = Path(file.name)
    try:
        temporary.write_text(encoded, encoding="utf-8")
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def current_day(value, cutoff, max_age=None):
    try:
        day = pd.Timestamp(value).date()
    except (TypeError, ValueError):
        return None
    age = (cutoff - day).days if not pd.isna(day) else -1
    return day if age >= 0 and (max_age is None or age <= max_age) else None


def dated_json(path, key, cutoff, max_age=None):
    obj = read_json(path)
    if not isinstance(obj, dict):
        return {}
    return obj if current_day(obj.get(key), cutoff, max_age) else {}


def formal_votes(rows: pd.DataFrame, cutoff: date) -> dict:
    """The approval list scopes validation to the model's original horizon."""
    q = rows.loc[rows["模型"].isin(FORMAL_MODELS) & rows["状态"].eq("有效") & rows["方向"].isin(["多", "空"])].copy()
    q["日期"] = q["日期"].map(lambda d: current_day(d, cutoff, 10))
    q = q.dropna(subset=["日期"])
    q = q.sort_values("日期", kind="stable").drop_duplicates(["模型", "代码", "日期"], keep="last")
    # A new dated model snapshot supersedes the earlier roster. Zero rows in a registry
    # file are handled by the publisher and included in the caller's current roster.
    if q.empty:
        return {}
    result = signals.consensus(q, max_age_days=10, statuses=("有效",))
    return {r["代码"]: {"bull_votes": int(r["看多"]), "bear_votes": int(r["看空"]), "net_votes": int(r["净票"]),
                       "label": r["共识"], "scope": "validated long-horizon selection",
                       "models": sorted(q.loc[q["代码"].eq(r["代码"]), "模型"].unique())}
            for r in result.to_dict("records")}


def approved_votes(rows, w3data, cutoff):
    roster = w3data.get("价值前20", {})
    if w3data:
        active = roster.get("名单", []) if current_day(roster.get("计算日"), cutoff, 10) else []
        rows = rows.loc[~rows["模型"].eq("价值因子") | rows["代码"].isin(active)]
    return formal_votes(rows, cutoff)


def observed(items: list[dict], dimension: str) -> list[dict]:
    return [{"direction": x["方向"], "description": x["信号"], "score_eligible": False}
            for x in items if x["维度"] == dimension]


def section(dim: str, values: dict, items: list[dict], source: str, as_of=None) -> dict:
    obs = observed(items, dim)
    status = "observation" if obs or any(k != "说明" and v is not None for k, v in values.items()) else "missing"
    return {"label": DIMENSIONS[dim], "status": status, "as_of": as_of, "source": source,
            "metrics": values, "signals": obs}


def market_probabilities(path: Path, cutoff: date) -> dict:
    if not path.is_file():
        return {}
    data = pd.read_csv(path, index_col=0, parse_dates=True).sort_index().loc[:pd.Timestamp(cutoff)]
    if data.empty:
        return {}
    last = data[["预测上涨20", "预测大跌20", "预测波动20"]].dropna(how="all")
    if last.empty:
        return {}
    row, session = last.iloc[-1], last.index[-1].date()
    if not current_day(session, cutoff, 7):
        return {}
    base = data.loc[last.index[-1]]
    out = {"ticker": "SPY", "as_of": session, "horizon_sessions": 20, "status": "observation",
           "source": "data/forecast/spy_oos.csv", "up": row["预测上涨20"], "not_up": 1 - row["预测上涨20"],
           "down_over_5pct": row["预测大跌20"],
           "annualized_volatility": row["预测波动20"], "baseline_up": base["基准上涨20"],
           "baseline_down_over_5pct": base["基准大跌20"],
           "meaning": "Quarterly walk-forward series; downside event is measured from next open and is independent of positive return."}
    matured = data.iloc[:-21].loc["2022-01-01":]  # do not treat recent unmatured labels as outcomes
    for key, label in (("up", "上涨20"), ("down_over_5pct", "大跌20")):
        aligned = matured[[label, f"预测{label}", f"基准{label}"]].dropna()
        y = aligned[label]
        bl = (aligned[f"基准{label}"] - y).pow(2).mean()
        out.setdefault("historical", {})[key] = {
            "sample_count": len(y), "event_rate": y.mean(), "first_signal": y.index.min(), "last_signal": y.index.max(),
            "brier_skill": 1 - (aligned[f"预测{label}"] - y).pow(2).mean() / bl if pd.notna(bl) and bl > 0 else None}
    return out


def option_snapshot(root: Path, ticker: str, cutoff: date) -> dict:
    archive = root / "data/options_daily"
    for file in reversed(sorted(archive.glob("*.csv"))):
        if not re.fullmatch(r"\d{4}-\d{2}-\d{2}", file.stem) or not current_day(file.stem, cutoff, 10):
            continue
        table = pd.read_csv(file)
        rows = table.loc[table["代码"].eq(ticker) & table["GEX"].notna()]
        for row in reversed(rows.to_dict("records")):
            if day := current_day(row["日期"], cutoff, 10):
                return {"status": "observation", "as_of": day, "source": file.relative_to(root).as_posix(),
                        "gex_usd_per_1pct": row["GEX"], "flip": row.get("翻转位"),
                        "call_wall": row.get("call墙"), "put_wall": row.get("put墙")}
    # Existing repositories may only have the legacy level-report artifact.
    file = root / "backtests/results" / f"levels_{ticker}.txt"
    if not file.is_file():
        return {}
    content = file.read_text(encoding="utf-8")
    label = re.search(r"数据截至 (\d{4}-\d{2}-\d{2})", content)
    gex = re.search(r"做市商 gamma 合计.*?：([+-]?[\d.]+) 十亿美元", content)
    if label and gex and (day := current_day(label[1], cutoff, 10)):
        def level(pattern):
            match = re.search(pattern, content)
            return float(match[1]) if match else None
        return {"status": "observation", "as_of": day, "source": file.relative_to(root).as_posix(),
                "gex_usd_per_1pct": float(gex[1]) * 1e9, "flip": level(r"gamma 翻转位（估算）：([\d.]+)"),
                "call_wall": level(r"call wall[^：\n]*：([\d.]+)"), "put_wall": level(r"put wall[^：\n]*：([\d.]+)")}
    return {}


def attach_intraday(snapshot: dict, intraday: dict) -> dict:
    snapshot["intraday"] = {k: v for k, v in intraday.items() if k != "rows"}
    for ticker, row in snapshot["instruments"].items():
        row["dimensions"]["MA"]["intraday"] = intraday.get("rows", {}).get(ticker)
    return snapshot
