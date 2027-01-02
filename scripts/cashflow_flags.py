"""每周更新财务质量警示（基本面工作流在 SEC 数据更新后调用）。只显示，0 票。

输入：fundamentals_pit.parquet、shared/关注股.txt、data/resonance_board.csv（股票范围）、data/signals/价值因子.csv、data/sector_map.csv
输出：data/cashflow_flags.csv（共振榜每天读取）、shared/财务质量.md（关注股表 + 便宜但现金流为负）
用法：python scripts/cashflow_flags.py out/fundamentals_pit.parquet
💭 研究数据，不构成投资建议。
"""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from quant_lab import cashflow_flags as cf  # noqa: E402
from quant_lab.scanners import read_watchlist  # noqa: E402

ETFS = {"SPY", "QQQ", "DIA", "IWM"}


def main(argv: list[str]) -> int:
    facts = pd.read_parquet(argv[0])
    asof = pd.Timestamp(argv[1]) if len(argv) > 1 else pd.Timestamp.now(tz="America/New_York").tz_localize(None).normalize()
    watch = [t for t in read_watchlist(ROOT / "shared/关注股.txt") if t not in ETFS]
    v = pd.read_csv(ROOT / "data/signals/价值因子.csv", dtype={"日期": str})
    vday = v["日期"].max()
    value = list(v.loc[v["日期"] == vday, "代码"])
    smap = pd.read_csv(ROOT / "data/sector_map.csv").set_index("代码")["行业ETF"].to_dict()
    universe = sorted(set(watch) | set(value) | set(smap))
    out = cf.build(facts, universe, smap, asof)
    out.to_csv(ROOT / "data/cashflow_flags.csv", index=False)

    x = out.set_index("代码")
    bad = [t for t in value if x.at[t, "状态"] == cf.WARN]
    miss = [t for t in value if x.at[t, "状态"] == cf.MISSING]
    L = [f"# 财务质量 · {asof.date()}（SEC 数据，按申报日）", "",
         f"**便宜但经营现金流为负**（价值因子 {vday} 名单 {len(value)} 只里）：" + ("、".join(f"⚠️ {t}" for t in bad) or "无") + "。",
         f"缺数据（没检查）：{'、'.join(miss) or '无'}。", "",
         "💭 价值因子名单本身不改。SQM 正式买入会排除 ⚠️ 现金流为负；现金流为负要先查原因（备货、应收账款、烧钱扩张各不相同）。", "",
         "## 关注股", "", "| 代码 | 状态 | 经营现金流（亿美元） | 净利润（亿美元） | F 分数 | 申报日 |", "|---|---|---:|---:|---:|---|"]
    order = {cf.WARN: 0, cf.OK: 1, cf.NA: 2, cf.MISSING: 3}
    w = x.loc[watch].assign(o=lambda d: d["状态"].map(order)).sort_values(["o", "F分数"], ascending=[True, False], kind="stable")
    for t, r in w.iterrows():
        fs = "—" if pd.isna(r["F分数"]) else f"{r['F分数']:.0f}/{r['F项数']:.0f}"
        L.append(f"| {t} | {r['状态']} | {cf.yi(r['经营现金流'])} | {cf.yi(r['净利润'])} | {fs} | {r['申报日'] or '—'} |")
    L += ["", "F 分数（皮奥特洛斯基）看财务同比改善，对高速成长股偏严，低分不等于公司差。现金流和净利润为最近申报的 12 个月（多为年报），可能已过去好几个月，看申报日。",
          "", "不构成投资建议。"]
    (ROOT / "shared/财务质量.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print(L[2], L[3], sep="\n")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
