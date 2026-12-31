"""DPIM V2.0 三日同样本对照：只打印汇总，不打印逐笔。准确率无真值 = N/A。

用法（授权环境，私库 CSV，不把原始数据写入公开库）：
  python -m quant_lab.dpim_compare --archive-dir <私库>/darkpool_trades --days 2026-12-28:2026-12-30

没有本地归档时只报告缺项，不假装已对照。不构成投资建议。
"""
from __future__ import annotations

import argparse
import sys
from collections import Counter, defaultdict
from pathlib import Path

from quant_lab.dpim_resolve import (
    PRODUCTION_WEIGHT,
    classify_row,
    load_archive_csv,
    resolve_prints,
    session_of,
)

GRADES = ("A", "B", "C", "U", "X")


def _old_side(row: dict) -> str:
    text = str(row.get("推断方向") or "")
    if text in ("偏买", "买", "BUY", "buy"):
        return "buy"
    if text in ("偏卖", "卖", "SELL", "sell"):
        return "sell"
    return "unk"


def _bucket():
    return {"n": 0, "notional": 0.0, "grades": {g: {"n": 0, "notional": 0.0} for g in GRADES},
            "old": {"buy": 0.0, "sell": 0.0, "unk": 0.0},
            "disagree_n": 0, "geo_n": 0, "causal_n": 0}


def _add(bucket, row, dpim):
    money = float(row.get("money") or 0)
    bucket["n"] += 1
    bucket["notional"] += money
    g = dpim.get("grade") or "U"
    if g not in bucket["grades"]:
        g = "U"
    bucket["grades"][g]["n"] += 1
    bucket["grades"][g]["notional"] += money
    old = _old_side(row)
    bucket["old"][old] += money
    new = "buy" if dpim.get("grade") in ("A", "B") and dpim.get("side") == 1 else (
        "sell" if dpim.get("grade") in ("A", "B") and dpim.get("side") == -1 else "unk")
    if old != new:
        bucket["disagree_n"] += 1
    if dpim.get("position") not in ("NO_QUOTE_OR_INVALID", "INVALID", None, ""):
        bucket["geo_n"] += 1
    if dpim.get("certified"):
        bucket["causal_n"] += 1


def _fmt_cov(part, total_n, total_m):
    n, m = part["n"], part["notional"]
    pn = (100.0 * n / total_n) if total_n else 0.0
    pm = (100.0 * m / total_m) if total_m else 0.0
    return f"{n} 笔 / {m:.0f} 美元（笔数 {pn:.1f}% / 金额 {pm:.1f}%）"


def summarize(rows: list[dict], resolved: list[dict]) -> dict:
    reasons = Counter()
    cond_missing = Counter()
    time_missing = Counter()
    slices = {
        "archive_1m": _bucket(),
        "board_5m": _bucket(),
        "regular_1m": _bucket(),
        "regular_5m": _bucket(),
    }
    for row, got in zip(rows, resolved):
        dpim = got.get("dpim") or {}
        money = float(row.get("money") or 0)
        if money < 1_000_000:
            continue
        _add(slices["archive_1m"], row, dpim)
        if money >= 5_000_000:
            _add(slices["board_5m"], row, dpim)
        sess = session_of(row.get("ns"), row.get("when") or row.get("时段"))
        if sess == "regular":
            _add(slices["regular_1m"], row, dpim)
            if money >= 5_000_000:
                _add(slices["regular_5m"], row, dpim)
        for reason in str(dpim.get("reason") or "").split(","):
            if reason:
                reasons[reason] += 1
        if not row.get("quote_ts"):
            time_missing["missing_quote_ts"] += 1
        codes = str(row.get("条件码") or row.get("conditions") or "") or "(empty)"
        if dpim.get("grade") in ("U", "X"):
            cond_missing[codes] += 1
    return {"slices": slices, "reasons": reasons, "cond_missing": cond_missing, "time_missing": time_missing}


def render(summary: dict) -> str:
    lines = [
        "DPIM V2.0 影子对照（只汇总，不输出逐笔）",
        f"PRODUCTION_WEIGHT={PRODUCTION_WEIGHT}",
        "准确率：N/A（无授权方向真值）",
        "几何覆盖与因果认证覆盖分开列示；缺 quote_ts 的旧档不认证严格方向。",
    ]
    labels = {
        "archive_1m": "归档 ≥$1M（全时段）",
        "board_5m": "看板 ≥$5M（全时段）",
        "regular_1m": "常规盘 ≥$1M",
        "regular_5m": "常规盘 ≥$5M",
    }
    for key, title in labels.items():
        b = summary["slices"][key]
        n, m = b["n"], b["notional"]
        lines.append("")
        lines.append(f"## {title}")
        lines.append(f"分母：{n} 笔 / {m:.0f} 美元")
        old_known = b["old"]["buy"] + b["old"]["sell"]
        lines.append(f"旧显示已知金额：{old_known:.0f}（买 {b['old']['buy']:.0f} / 卖 {b['old']['sell']:.0f} / 不明 {b['old']['unk']:.0f}）")
        geo = (100.0 * b["geo_n"] / n) if n else 0.0
        cau = (100.0 * b["causal_n"] / n) if n else 0.0
        lines.append(f"几何可分类：{b['geo_n']} 笔（{geo:.1f}%）；因果已认证 A/B：{b['causal_n']} 笔（{cau:.1f}%）")
        g = b["grades"]
        lines.append("A：" + _fmt_cov(g["A"], n, m))
        ab = {"n": g["A"]["n"] + g["B"]["n"], "notional": g["A"]["notional"] + g["B"]["notional"]}
        lines.append("A+B：" + _fmt_cov(ab, n, m))
        lines.append("C：" + _fmt_cov(g["C"], n, m))
        lines.append("U：" + _fmt_cov(g["U"], n, m))
        lines.append("X：" + _fmt_cov(g["X"], n, m))
        cons_n = sum(g[x]["n"] for x in GRADES)
        cons_m = sum(g[x]["notional"] for x in GRADES)
        lines.append(f"守恒：笔数 {cons_n}/{n}，金额 {cons_m:.0f}/{m:.0f}")
        lines.append(f"旧新分歧笔数：{b['disagree_n']}")
    lines.append("")
    lines.append("## 缺失原因（笔数）")
    if summary["reasons"]:
        for k, v in summary["reasons"].most_common():
            lines.append(f"{k}: {v}")
    else:
        lines.append("无")
    lines.append("## 按条件码的未知/异常")
    if summary["cond_missing"]:
        for k, v in summary["cond_missing"].most_common():
            lines.append(f"{k}: {v}")
    else:
        lines.append("无")
    lines.append("## 时间缺失")
    if summary["time_missing"]:
        for k, v in summary["time_missing"].most_common():
            lines.append(f"{k}: {v}")
    else:
        lines.append("无")
    return "\n".join(lines) + "\n"


def days_between(spec: str) -> list[str]:
    first, _, last = spec.partition(":")
    import pandas as pd
    start = pd.Timestamp(first[:10])
    end = pd.Timestamp((last or first)[:10])
    out = []
    cur = start
    while cur <= end:
        out.append(str(cur.date()))
        cur += pd.Timedelta(days=1)
    return out


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="DPIM V2.0 aggregate comparison; prints summaries only")
    p.add_argument("--archive-dir", required=True, help="private darkpool_trades directory")
    p.add_argument("--days", default="2026-12-28:2026-12-30")
    p.add_argument("--fetch", action="store_true", help="optional SIP historical backfill; requires APCA_* env")
    args = p.parse_args(argv)
    folder = Path(args.archive_dir)
    rows = []
    missing_days = []
    for day in days_between(args.days):
        path = folder / f"{day}.csv"
        if not path.is_file():
            missing_days.append(day)
            continue
        rows.extend(load_archive_csv(path))
    if missing_days:
        print("缺少归档日期：" + ",".join(missing_days))
    if not rows:
        print("没有读到私库归档。真实三日对照须在所有者电脑的授权环境另跑。准确率 N/A。")
        return 2
    resolved = resolve_prints(rows, allow_network=bool(args.fetch))
    text = render(summarize(rows, resolved))
    sys.stdout.write(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
