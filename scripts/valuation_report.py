"""V3.0 C01 智能估值：读 data/valuation/inputs/<代码>.json → reports/valuation/<代码>.md 和 .json（sqrc.analysis_result.v1）。

python scripts/valuation_report.py [TSLA NVDA ...]   # 不写代码 = 全部
💭 观察，0 票：不写 data/signals，不改登记表和权重，没有接进工作流。不构成投资建议。"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
import valuation_inputs as vi  # noqa: E402
from quant_lab.valuation import evaluate  # noqa: E402
from quant_lab.valuation import history as H  # noqa: E402
from quant_lab.valuation.engine import to_analysis_result  # noqa: E402
from quant_lab.valuation.facts import load  # noqa: E402
from quant_lab.valuation.params import VERSION  # noqa: E402
from quant_lab.valuation.snapshot import to_snapshot  # noqa: E402
from quant_lab.valuation.report import pct, render, u  # noqa: E402

IN, OUT = ROOT / "data" / "valuation" / "inputs", ROOT / "reports" / "valuation"


def hist(t: str, ctx) -> dict | None:
    rows, ex, ev, rf = ctx
    if t not in rows or len(rows[t]) < 4:
        return None                                   # 新上市：历史不够，不画
    c, e = vi.close_of(t), ev.get(t, ())
    o = H.multiples(c, rows[t], e)
    q = H.fair_values(c, rows[t], rf, vi.beta_of(c), e)
    d = OUT / "history"
    d.mkdir(exist_ok=True)
    (d / f"{t}.svg").write_text(H.svg(o, q, t), encoding="utf-8")
    w = o[o.index > o.index[-1] - pd.DateOffset(years=5)]
    w = w.groupby(w.index.to_period("W")).tail(1)
    w.drop(columns="period_end").round(4).to_csv(d / f"{t}.csv")                 # 每周最后一个交易日
    r = [{k: str(v.date()) if hasattr(v, "date") else None if isinstance(v, float) and pd.isna(v) else round(v, 4) if isinstance(v, float) else v for k, v in z.items()} for z in q.to_dict("records")]
    end = {z["日期"][:4]: z for z in r if z["日期"][5:7] == "12" and z["日期"][:4] != str(c.index[-1].year)}
    return {"表": H.table(o), "价值": r, "年末": list(end.values()), "一年前": str((c.index[-1] - pd.DateOffset(years=1)).date())}


def main(argv: list[str]) -> int:
    names = [a.upper() for a in argv] or sorted(p.stem for p in IN.glob("*.json"))
    OUT.mkdir(parents=True, exist_ok=True)
    rows, bad, ctx = [], 0, vi.context()
    for t in names:
        try:
            f = load(IN / f"{t}.json")
            r = evaluate(f)
            h = hist(t, ctx)
        except (OSError, ValueError) as e:
            print(f"❌ {t}：{e}")
            bad += 1
            continue
        stamp = f"{f.price_as_of}T21:00:00Z"            # 固定时间戳：同样输入得到同样文件
        (OUT / f"{t}.md").write_text(render(f, r, h), encoding="utf-8")
        (OUT / f"{t}.json").write_text(json.dumps(to_analysis_result(f, r, stamp, h), ensure_ascii=False, indent=1, allow_nan=False) + "\n", encoding="utf-8")
        (OUT / "snapshots").mkdir(exist_ok=True)
        (OUT / "snapshots" / f"{t}.json").write_text(json.dumps(to_snapshot(f, stamp), ensure_ascii=False, indent=1, allow_nan=False) + "\n", encoding="utf-8")
        v = r["区间"]
        g = r["反推10年复合增长"]
        rows.append(f"| [{t}]({t}.md) | {r['类型']} | {r['主方法']} | {u(f.price)} | {' / '.join(u(x) for x in v) if v else '—'} | {r['结论']} | {pct(g) if g is not None else '不适用' if f.business in ('bank', 'reit') else '无法解释'} | {r['可信度']} |")
        print(rows[-1])
    if not argv:
        head = ["# 智能估值总览", "", f"引擎 {VERSION}｜💭 观察，0 票，不进入正式模型。三个数是悲观 / 基准 / 乐观，不是目标价，也不是概率。", "",
                "| 代码 | 类型 | 主方法 | 现价 | 价值区间 | 位置 | 市场隐含 10 年营收年增长 | 可信度 |", "|---|---|---|---:|---|---|---:|---|"]
        (OUT / "README.md").write_text("\n".join(head + rows + ["", "“无法解释”：在基准利润率下，再高的增长假设（起始 150%）也得不到现价，说明市场计入了模型没有包含的价值。", "",
                                       "回测和局限见 `shared/设计/SQRC-V3.0-C01-智能估值数学设计.md`。不构成投资建议。"]) + "\n", encoding="utf-8")
    return 1 if bad else 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
