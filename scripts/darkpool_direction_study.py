"""用已有的暗池方向日度汇总做 DP1 回测。不下载逐笔，不补造缺失。"""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from quant_lab.darkpool_direction_study import (  # noqa: E402
    assign_quintiles, block_ratio, evaluate, render, resonance_universe,
)

OUT = ROOT / "reports" / "eval" / "暗池方向回测-2026-12.md"
DIRECTION = ROOT / "data" / "darkpool" / "direction_daily.csv"


def _turnover(tickers: list[str]) -> pd.DataFrame:
    rows = []
    for ticker in tickers:
        path = ROOT / "data" / "flow" / f"{ticker}.csv"
        if not path.is_file():
            continue
        frame = pd.read_csv(path, usecols=lambda name: name in {"日期", "成交额"})
        if not {"日期", "成交额"} <= set(frame.columns):
            continue
        frame["代码"] = ticker
        rows.append(frame)
    return pd.concat(rows, ignore_index=True) if rows else pd.DataFrame(columns=["日期", "代码", "成交额"])


def _opens(tickers: list[str]) -> pd.DataFrame:
    frames = []
    for ticker in tickers:
        path = ROOT / "data" / "kline" / f"{ticker}.csv"
        if not path.is_file():
            continue
        frame = pd.read_csv(path, usecols=["日期", "Open"])
        frame["日期"] = pd.to_datetime(frame["日期"], errors="coerce")
        series = frame.dropna(subset=["日期"]).set_index("日期")["Open"].astype(float)
        series.name = ticker
        frames.append(series[~series.index.duplicated(keep="last")])
    if not frames:
        return pd.DataFrame()
    return pd.concat(frames, axis=1).sort_index()


def build() -> dict:
    pool = resonance_universe(ROOT)
    direction = pd.read_csv(DIRECTION) if DIRECTION.is_file() else pd.DataFrame()
    tickers = sorted(direction["ticker"].dropna().astype(str).unique()) if "ticker" in direction else []
    ratios = block_ratio(direction, _turnover(tickers))
    assigned = assign_quintiles(ratios)
    usable = ratios["净买占比"].notna()
    results = []
    if assigned["分档"].notna().any():
        opens = _opens(sorted(assigned.loc[assigned["分档"].notna(), "代码"].unique()))
        dates = pd.DatetimeIndex(sorted(pd.to_datetime(assigned.loc[assigned["分档"].notna(), "日期"].unique())))
        split = dates[max(0, int(len(dates) * 0.7) - 1)]
        results = [evaluate(assigned, opens, horizon, split) for horizon in (5, 20)]
    else:
        results = [{"持有": horizon, "样本笔数": 0, "天数": 0, "结论": "无效", "发现期": None, "验证期": None, "各档": {}}
                   for horizon in (5, 20)]
    verdict = "有效" if results and all(item["结论"] == "有效" for item in results) else "无效"
    return {
        "说明": "OF1 没有钥匙，也没有主动方真值，不能说报价法更准。暗池方向仍用成交前 NBBO；价差内部保持未知，不用涨跌规则。",
        "池日期": str(pd.read_csv(ROOT / "data" / "resonance_board.csv", usecols=["price_as_of"])["price_as_of"].max())
        if (ROOT / "data" / "resonance_board.csv").is_file() else "",
        "池股票": len(pool),
        "方向股票": len(tickers),
        "方向日期": int(ratios["日期"].nunique()) if len(ratios) else 0,
        "方向起": str(min(ratios["日期"])) if len(ratios) else "",
        "方向止": str(max(ratios["日期"])) if len(ratios) else "",
        "有占比": int(usable.sum()),
        "剔除到期": int((ratios["到期日"] & usable).sum()) if len(ratios) else 0,
        "可分档": int(assigned["分档"].notna().sum()) if len(assigned) else 0,
        "可分类中位": float(ratios["可分类占比"].median()) if ratios["可分类占比"].notna().any() else None,
        "总结": verdict,
        "结果": results,
    }


def main() -> int:
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(render(build()), encoding="utf-8", newline="\n")
    print(f"[DP1] {OUT}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
