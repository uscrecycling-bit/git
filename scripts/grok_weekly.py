"""K3：七大股加 QQQ、VOO、SOXX 周报。观察，不构成投资建议。

用最近一个收盘日。资金用去掉月度期权到期日之后的 5/20 日。
判断写入 data/signals/ai_grok.csv，模型名“Grok判断”，状态“观察”。
"""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from quant_lab.option_expiry import expiry_dates  # noqa: E402
from sector_flow import _closes, _ma_side, _window  # noqa: E402

NAMES = ("AAPL", "MSFT", "GOOGL", "AMZN", "META", "NVDA", "TSLA", "QQQ", "VOO", "SOXX")


def _return(close: pd.Series, n: int) -> float | None:
    if close is None or len(close) <= n:
        return None
    base = close.iloc[-1 - n]
    if not base:
        return None
    return float(close.iloc[-1] / base - 1)


def _flow_windows(path: Path, expiries: set) -> dict:
    if not path.exists():
        return {}
    frame = pd.read_csv(path, usecols=lambda name: name in {"日期", "成交额", "主动净流入", "大单净买"})
    if "日期" not in frame.columns:
        return {}
    frame["日期"] = pd.to_datetime(frame["日期"], errors="coerce")
    for column in ("成交额", "主动净流入", "大单净买"):
        if column not in frame.columns:
            frame[column] = pd.NA
        frame[column] = pd.to_numeric(frame[column], errors="coerce")
    frame = frame.dropna(subset=["日期"]).sort_values("日期")
    if frame.empty:
        return {}
    dates = [pd.Timestamp(day).date() for day in frame["日期"]]
    return {n: _window(dates, frame["大单净买"].tolist(), frame["主动净流入"].tolist(),
                       frame["成交额"].tolist(), n, expiries) for n in (5, 20)}


def _sentiment(folder: Path, ticker: str) -> dict | None:
    path = folder / "latest.csv"
    if not path.exists():
        return None
    frame = pd.read_csv(path)
    hit = frame.loc[frame["代码"].astype(str).eq(ticker)]
    if hit.empty:
        return None
    row = hit.iloc[-1]
    return {"日期": str(row["日期"]), "分数": row["分数"], "档位": row["档位"]}


def _market(path: Path) -> dict | None:
    if not path.exists():
        return None
    frame = pd.read_csv(path)
    if frame.empty:
        return None
    row = frame.iloc[-1]
    return {"日期": str(row["date"])[:10], "状态": row["state"], "分数": row["score"]}


def _tech_side(close: pd.Series | None) -> str | None:
    if close is None:
        return None
    above50, above200 = _ma_side(close, 50), _ma_side(close, 200)
    if above50 == "之上" and above200 == "之上":
        return "偏多"
    if above50 == "之下" and above200 == "之下":
        return "偏空"
    if above50 is None and above200 is None:
        return None
    return "中性"


def _flow_side(window: dict | None) -> str | None:
    if not window or window.get("大单净买") is None:
        return None
    value = window["大单净买"]
    if value > 0:
        return "偏多"
    if value < 0:
        return "偏空"
    return "中性"


def judge(tech: str | None, flow: str | None) -> tuple[str, str]:
    if tech is None or flow is None:
        return "中性", "技术或去掉到期日后的资金缺失，不补方向"
    if tech == flow and tech in {"偏多", "偏空"}:
        return tech, "技术和去掉到期日后的 20 日大单同向"
    return "中性", "技术和资金不同向，或有一侧是中性"


def build(root: Path = ROOT) -> dict:
    closes = {name: _closes(root / "data/kline" / f"{name}.csv") for name in NAMES}
    dates = [series.index.max() for series in closes.values() if series is not None and len(series)]
    as_of = pd.Timestamp(max(dates)).date() if dates else None
    start = min(series.index.min().date() for series in closes.values() if series is not None) if dates else as_of
    expiries = expiry_dates(start, as_of) if as_of else set()
    market = _market(root / "data/risk_on_off.csv")
    rows = []
    for name in NAMES:
        close = closes[name]
        windows = _flow_windows(root / "data/flow" / f"{name}.csv", expiries)
        tech = _tech_side(close)
        flow = _flow_side(windows.get(20))
        direction, reason = judge(tech, flow)
        rows.append({
            "代码": name,
            "收盘": None if close is None else float(close.iloc[-1]),
            "价格截至": None if close is None else pd.Timestamp(close.index[-1]).date().isoformat(),
            "5日涨跌": _return(close, 5),
            "20日涨跌": _return(close, 20),
            "50日线": None if close is None else _ma_side(close, 50),
            "200日线": None if close is None else _ma_side(close, 200),
            "技术": tech,
            "资金": windows,
            "资金方向": flow,
            "情绪": _sentiment(root / "data/fear_greed", name),
            "方向": direction,
            "理由": reason,
        })
    return {"as_of": None if as_of is None else as_of.isoformat(), "market": market, "names": rows}


def _pct(value) -> str:
    if value is None or pd.isna(value):
        return "—"
    return f"{float(value):.2%}"


def _yi(value) -> str:
    if value is None or pd.isna(value):
        return "—"
    return f"{float(value) / 1e8:.2f} 亿"


def render(result: dict) -> str:
    market = result["market"] or {}
    lines = [
        f"# 七大股周报（截至 {result['as_of'] or '—'}）",
        "",
        "观察。资金已去掉月度期权到期日。缺的数据留空。不构成投资建议。",
        "",
        f"大盘：{market.get('状态', '不可用')}，Risk On/Off 截至 {market.get('日期', '—')}，分数 {market.get('分数', '—')}。",
        "",
    ]
    for row in result["names"]:
        flow5 = (row["资金"] or {}).get(5) or {}
        flow20 = (row["资金"] or {}).get(20) or {}
        mood = row["情绪"]
        mood_text = "不可用" if not mood else f"{mood['档位']} {mood['分数']}（{mood['日期']}）"
        lines += [
            f"## {row['代码']}",
            "",
            f"价格截至 {row['价格截至'] or '—'}，收盘 {row['收盘'] if row['收盘'] is not None else '—'}。",
            f"技术：5 日 {_pct(row['5日涨跌'])}，20 日 {_pct(row['20日涨跌'])}，"
            f"50 日线 {row['50日线'] or '—'}，200 日线 {row['200日线'] or '—'}。",
            f"资金：5 日大单 {_yi(flow5.get('大单净买'))}，占成交额 {_pct(flow5.get('大单占成交额'))}，"
            f"主动净流入 {_yi(flow5.get('主动净流入'))}，剔除到期日 {flow5.get('剔除到期日', '—')} 天。",
            f"资金：20 日大单 {_yi(flow20.get('大单净买'))}，占成交额 {_pct(flow20.get('大单占成交额'))}，"
            f"主动净流入 {_yi(flow20.get('主动净流入'))}，剔除到期日 {flow20.get('剔除到期日', '—')} 天。",
            f"情绪：{mood_text}。",
            f"判断：{row['方向']}。{row['理由']}。状态：观察。",
            "",
        ]
    return "\n".join(lines)


def write_signals(result: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fresh = pd.DataFrame([{
        "日期": row["价格截至"] or result["as_of"],
        "代码": row["代码"],
        "方向": row["方向"],
        "强度": 50 if row["方向"] == "中性" else 60,
        "止损": "",
        "模型": "Grok判断",
        "状态": "观察",
    } for row in result["names"]])
    if path.exists():
        old = pd.read_csv(path)
        old = old.loc[~((old["模型"] == "Grok判断") & old["代码"].isin(fresh["代码"]) & old["日期"].astype(str).isin(fresh["日期"].astype(str)))]
        fresh = pd.concat([old, fresh], ignore_index=True)
    fresh.to_csv(path, index=False, lineterminator="\n")


def main() -> int:
    result = build(ROOT)
    stamp = result["as_of"] or "无日期"
    path = ROOT / "shared/分析报告/Grok" / f"七大股周报-{stamp}.md"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(render(result), encoding="utf-8")
    write_signals(result, ROOT / "data/signals/ai_grok.csv")
    print(f"[K3] {path.name}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
