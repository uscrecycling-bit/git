"""FINRA/Alpaca off-exchange volume and ratio charts.

ATS transaction volume is weekly and delayed by FINRA; daily off-exchange share and
FINRA short-volume ratio use daily source files. No series is presented as a verified signal.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "reports" / "dashboard"


def _rolling(values: pd.Series, window: int) -> pd.Series:
    return pd.to_numeric(values, errors="coerce").rolling(window, min_periods=window).mean()


def build_metrics(ats: pd.DataFrame, flow: pd.DataFrame, finra: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Return values and matching 20-observation means; ATS observations are weekly."""
    result = {}
    if not ats.empty and {"weekStartDate", "暗池股数"} <= set(ats.columns):
        a = ats.copy()
        a["weekStartDate"] = pd.to_datetime(a["weekStartDate"], errors="coerce")
        a["暗池股数"] = pd.to_numeric(a["暗池股数"], errors="coerce")
        a = a.dropna(subset=["weekStartDate", "暗池股数"]).drop_duplicates("weekStartDate", keep="last").sort_values("weekStartDate").set_index("weekStartDate")
        result["ats_volume"] = pd.DataFrame({"value": a["暗池股数"], "mean20": _rolling(a["暗池股数"], 20)})
    if not flow.empty and {"日期", "场外占比"} <= set(flow.columns):
        f = flow.copy()
        f["日期"] = pd.to_datetime(f["日期"], errors="coerce")
        f["场外占比"] = pd.to_numeric(f["场外占比"], errors="coerce")
        f = f.dropna(subset=["日期", "场外占比"]).drop_duplicates("日期", keep="last").sort_values("日期").set_index("日期")
        result["off_exchange_ratio"] = pd.DataFrame({"value": f["场外占比"], "mean20": _rolling(f["场外占比"], 20)})
    if not finra.empty and {"date", "short", "total"} <= set(finra.columns):
        q = finra.copy()
        q["date"] = pd.to_datetime(q["date"], errors="coerce")
        q["short"] = pd.to_numeric(q["short"], errors="coerce")
        q["total"] = pd.to_numeric(q["total"], errors="coerce")
        q["ratio"] = q["short"] / q["total"].where(q["total"] > 0)
        q = q.dropna(subset=["date", "ratio"]).drop_duplicates("date", keep="last").sort_values("date").set_index("date")
        result["short_ratio"] = pd.DataFrame({"value": q["ratio"], "mean20": _rolling(q["ratio"], 20)})
    return result


def draw(ticker: str) -> Path:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ticker = ticker.upper()
    base = ROOT / "data"
    ats_path = base / "darkpool" / f"{ticker}.csv"
    flow_path = base / "flow" / f"{ticker}.csv"
    finra_path = base / "finra_short" / f"{ticker}.csv"
    ats = pd.read_csv(ats_path) if ats_path.is_file() else pd.DataFrame()
    flow = pd.read_csv(flow_path) if flow_path.is_file() else pd.DataFrame()
    finra = pd.read_csv(finra_path) if finra_path.is_file() else pd.DataFrame()
    metrics = build_metrics(ats, flow, finra)

    fig, axes = plt.subplots(3, 1, figsize=(10, 9))
    specs = [
        ("ats_volume", "FINRA ATS 暗池成交量（周频，延迟发布）", "股", True, "20 周均值"),
        ("off_exchange_ratio", "Alpaca SIP 场外成交占比（日频）", "%", False, "20 日均值"),
        ("short_ratio", "FINRA 场外卖空占比（日频）", "%", False, "20 日均值"),
    ]
    for ax, (key, title, unit, percent, avg_label) in zip(axes, specs):
        frame = metrics.get(key)
        if frame is None or frame.empty:
            ax.text(.5, .5, "数据不足", ha="center", va="center", transform=ax.transAxes)
            ax.set_title(title, loc="left")
            ax.set_axis_off()
            continue
        value = frame["value"] * (100 if percent else 1)
        mean = frame["mean20"] * (100 if percent else 1)
        ax.plot(value.index, value.values, color="#2764ae", lw=1.1, label="实际值")
        ax.plot(mean.index, mean.values, color="#e87520", lw=1.1, ls="--", label=avg_label)
        ax.set_title(title, loc="left", fontsize=10)
        ax.set_ylabel(unit)
        ax.grid(alpha=.25)
        ax.legend(loc="upper left", fontsize=8)
    fig.suptitle(f"{ticker} 暗池 / 场外指标（观察 · 💭 未验证）", x=.08, ha="left")
    fig.text(.99, .01, "FINRA ATS 为延迟周频；场外占比来自 SIP；卖空占比含 ATS 与其他场外报告设施。未验证，不计入评分。", ha="right", fontsize=8, color="#666")
    fig.tight_layout(rect=(0, .03, 1, .96))
    target = OUT / ticker / "8_DarkpoolMetrics.png"
    target.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(target, dpi=100)
    plt.close(fig)
    return target


def main(tickers: list[str] | None = None) -> int:
    if tickers is None:
        focus = ROOT / "focus.txt"
        tickers = [line.split("#")[0].strip().upper() for line in focus.read_text(encoding="utf-8").splitlines() if line.split("#")[0].strip()] if focus.exists() else ["SPY"]
    for ticker in dict.fromkeys(tickers):
        path = draw(ticker)
        print(path.relative_to(ROOT))
    return 0


if __name__ == "__main__":
    raise SystemExit(main([x.upper() for x in sys.argv[1:]] or None))
