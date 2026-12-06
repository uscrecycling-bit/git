"""数据中心：全部股票的点时（PIT）基本面，按 SEC **申报日**入库（用户 2026-12-05：先做基本面和宏观长历史）。

来源：SEC companyfacts（XBRL，免费；需要 GitHub Secret SEC_USER_AGENT）。每家公司一次请求，限速每秒 < 10 次。
只保留派生后的事件，不存原始 JSON。同一期数字多次申报时只用第一次公布的（复用 quant_lab/fundamentals_pit）。

输出 fundamentals_pit.parquet（长表）：ticker, filed（申报日 = 最早可用日）, field, value
  field：净利润、盈利能力、应计质量、资产增长（年度）；SUE、EPS（季度）；股数（dei）
         + 选股大师用（2026-12-06）：营业利润、营收、经营现金流、总资产、流动资产/负债、有息负债、现金、固定资产、股东权益、EPS年、稀释股数、F分数、F项数、EPS3年增速
用法：python scripts/build_fundamentals.py <股票清单文件或 parquet> <输出目录>
💭 研究数据，不构成投资建议。
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def tickers_from(path: Path) -> list[str]:
    if path.suffix == ".parquet":
        return sorted(pd.read_parquet(path, columns=["ticker"])["ticker"].unique())
    return [ln.strip().upper() for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip() and not ln.startswith("#")]


def events_for(facts: dict) -> pd.DataFrame:
    """一家公司的全部 PIT 事件 → 长表（filed, field, value）。"""
    from quant_lab import fundamentals_pit as fp

    parts = []
    a = fp.annual_events(facts)
    if not a.empty:
        parts.append(a.melt(id_vars="filed", var_name="field", value_name="value").dropna())
    q = fp.quarterly_eps(facts)
    if not q.empty:
        if {"filed", "val"} <= set(q.columns):
            parts.append(q[["filed", "val"]].rename(columns={"val": "value"}).assign(field="EPS季度"))
        s = fp.sue_events(q)
        if not s.empty and {"filed", "SUE"} <= set(s.columns):
            parts.append(s[["filed", "SUE"]].rename(columns={"SUE": "value"}).assign(field="SUE"))
    m = fp.master_events(facts)  # 选股大师（格林布拉特 / 皮奥特洛斯基 / 林奇）用的年度原始数和 F 分数
    if not m.empty:
        parts.append(m)
    sh = fp.shares_events(facts)
    if not sh.empty:
        parts.append(sh.rename(columns={"shares": "value"}).assign(field="股数"))
    if not parts:
        return pd.DataFrame(columns=["filed", "field", "value"])
    out = pd.concat(parts, ignore_index=True)
    out["filed"] = pd.to_datetime(out["filed"])
    return out[["filed", "field", "value"]]


def main(argv: list[str]) -> int:
    from quant_lab import sec_edgar as se

    src, out = Path(argv[0]), Path(argv[1])
    out.mkdir(parents=True, exist_ok=True)
    tickers = tickers_from(src)
    table = json.loads(se._get("https://www.sec.gov/files/company_tickers.json"))
    cik = {r["ticker"].upper().replace(".", "-"): int(r["cik_str"]) for r in table.values()}
    rows, done, miss, fail = [], 0, 0, 0
    t0 = time.time()
    for i, t in enumerate(tickers):
        c = cik.get(t.upper())
        if c is None:
            miss += 1
            continue
        try:
            ev = events_for(se.fetch_company_facts_by_cik(c))
        except Exception:  # noqa: BLE001  单家失败不影响整体（如 404：基金 / 外国公司没有 XBRL）
            fail += 1
            continue
        if len(ev):
            rows.append(ev.assign(ticker=t))
            done += 1
        if i % 500 == 0:
            print(f"[基本面] {i}/{len(tickers)}，{time.time() - t0:.0f} 秒")
    x = pd.concat(rows, ignore_index=True) if rows else pd.DataFrame(columns=["ticker", "filed", "field", "value"])
    x = x[["ticker", "filed", "field", "value"]].sort_values(["ticker", "filed", "field"])
    x["value"] = x["value"].astype("float64")
    x.to_parquet(out / "fundamentals_pit.parquet", index=False, compression="zstd")
    print(f"[基本面] 有数据 {done} 只，无 CIK {miss}，失败 {fail}；共 {len(x)} 条事件 → fundamentals_pit.parquet")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
