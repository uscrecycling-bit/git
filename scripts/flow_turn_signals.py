"""每天扫 data/flow，写出资金转向。观察，不回测，不改权重。"""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from quant_lab.flow_turn import turns  # noqa: E402

FLOW = ROOT / "data" / "flow"
COLUMNS = ["日期", "大单净买", "成交额", "收盘"]


def scan(flow_dir: Path) -> tuple[pd.DataFrame, str, list[str], int]:
    rows = []
    dates = []
    covered = 0
    for path in sorted(flow_dir.glob("*.csv")):
        try:
            frame = pd.read_csv(path, usecols=lambda name: name in COLUMNS)
        except Exception:  # noqa: BLE001
            continue
        if not set(COLUMNS).issubset(frame.columns):
            continue
        covered += 1
        frame = frame.copy()
        frame["日期"] = pd.to_datetime(frame["日期"], errors="coerce")
        dates.extend(frame["日期"].dropna().dt.date.tolist())
        found = turns(frame)
        if found.empty:
            continue
        found.insert(1, "代码", path.stem)
        rows.append(found)
    if not dates:
        return pd.DataFrame(columns=["日期", "代码", "方向", "强度", "收盘"]), "", [], covered
    calendar = sorted(set(dates))
    as_of = calendar[-1].isoformat()
    recent = [day.isoformat() for day in calendar[-5:]]
    signals = pd.concat(rows, ignore_index=True) if rows else pd.DataFrame(
        columns=["日期", "代码", "方向", "强度", "收盘"])
    return signals, as_of, recent, covered


def _table(frame: pd.DataFrame) -> list[str]:
    if frame.empty:
        return ["没有。"]
    lines = ["| 代码 | 日期 | 方向 | 强度 | 收盘 |", "|---|---|---|---:|---:|"]
    for row in frame.itertuples(index=False):
        lines.append(f"| {row.代码} | {row.日期} | {row.方向} | {row.强度:.2f} | {row.收盘:.2f} |")
    return lines


def _top(signals: pd.DataFrame, dates: list[str], side: str, limit: int = 20) -> pd.DataFrame:
    chosen = signals.loc[signals["日期"].isin(dates) & signals["方向"].eq(side)]
    return chosen.sort_values(["强度", "代码"], ascending=[False, True]).head(limit)


def render(signals: pd.DataFrame, as_of: str, recent: list[str], covered: int) -> str:
    lines = [
        f"# 资金转向（{as_of or '无数据'}）",
        "",
        "观察，正式权重 0。没有回测。不构成投资建议。",
        "",
        f"截至 {as_of or '—'}。读了 {covered} 只有三列的资金文件。",
        "大单净买除以成交额，减去过去最多 40 个交易日的中位数，再除以标准差。只用当天以前的数据。",
        "不足 25 天、波动为 0、日均成交额低于 5,000 万美元，或者这天是每月第三个周五，都不计算。",
        "CUSUM：k = 0.5，h = 4。超过就出信号，然后那一边归零。",
        "",
        "## 今天转买",
        "",
    ]
    lines += _table(_top(signals, [as_of], "转买"))
    lines += ["", "## 今天转卖", ""]
    lines += _table(_top(signals, [as_of], "转卖"))
    lines += ["", f"## 最近 5 天转买（{'、'.join(recent)}）", ""]
    lines += _table(_top(signals, recent, "转买"))
    lines += ["", "## 最近 5 天转卖", ""]
    lines += _table(_top(signals, recent, "转卖"))
    lines += ["", "强度是出信号时的 CUSUM 值。不是收益，也不是胜率。", ""]
    return "\n".join(lines)


def write_signals(signals: pd.DataFrame, recent: list[str], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    chosen = signals.loc[signals["日期"].isin(recent)].copy()
    if chosen.empty:
        if not path.exists():
            pd.DataFrame(columns=["日期", "代码", "方向", "强度", "止损", "模型", "状态"]).to_csv(
                path, index=False, lineterminator="\n")
        return
    fresh = pd.DataFrame({
        "日期": chosen["日期"],
        "代码": chosen["代码"],
        "方向": chosen["方向"].map({"转买": "多", "转卖": "空"}),
        "强度": chosen["强度"].map(lambda value: f"{float(value):.2f}"),
        "止损": "",
        "模型": "资金转向",
        "状态": "观察",
    })
    if path.exists():
        old = pd.read_csv(path, dtype=str)
        fresh = pd.concat([old, fresh], ignore_index=True).drop_duplicates(["日期", "代码"], keep="last")
    fresh.to_csv(path, index=False, lineterminator="\n")


def main() -> int:
    signals, as_of, recent, covered = scan(FLOW)
    text = render(signals, as_of, recent, covered)
    markdown = ROOT / "shared" / "资金转向.md"
    markdown.write_text(text, encoding="utf-8")
    write_signals(signals, recent, ROOT / "data" / "signals" / "资金转向.csv")
    print(f"[资金转向] 截至 {as_of}，最近 5 天信号 {int(signals['日期'].isin(recent).sum()) if len(signals) else 0}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
