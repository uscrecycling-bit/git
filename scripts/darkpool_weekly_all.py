"""全市场暗池周数据（FINRA ATS 透明度，免费官方，延迟 2–4 周）——用户 2026-12-06：“数据库暗池数据也要增加”。

原来 data/darkpool/ 只有 9 只（macro_report 每只单独查）。这里按周把**所有股票 × 所有暗池**一次翻页拉下来，
汇总成每只股票每周一行（只存派生汇总，不存逐家原始明细）：
  暗池股数、暗池笔数、平均每笔股数、暗池家数、最大暗池（名称）、最大暗池占比、前三家占比（集中度）
输出：
  <out>/darkpool_weekly.parquet          全部历史（增量；发布到 Release data-prices，和 finra_short 同处）
  data/darkpool_weekly/latest.csv        每只股票最新一周一行 + 相比前 8 周均值（仓库里，网页和报告直接读）
用法：python scripts/darkpool_weekly_all.py <out 目录> [上一版 darkpool_weekly.parquet] [周数，默认 26]
💭 观察数据，不构成投资建议。
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import requests

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from quant_lab.free_data import FINRA_URL, UA  # noqa: E402

PAGE = 5000


def _col(d: pd.DataFrame, key: str) -> str | None:
    return next((c for c in d.columns if key.lower() in c.lower()), None)


def fetch_week(week: str, session=None, max_pages: int = 400) -> pd.DataFrame:
    """某一周（weekStartDate=周一）全部股票 × 全部暗池的原始行（只在内存里用）。
    先要“按股票 × 暗池”明细（ATS_W_SMBL_FIRM），拿不到再退回“按股票”汇总（ATS_W_SMBL，macro_report 一直在用的口径）。"""
    for code in ("ATS_W_SMBL_FIRM", "ATS_W_SMBL"):
        d = _fetch(week, code, session, max_pages)
        if len(d):
            return d
    return pd.DataFrame()


def _fetch(week: str, code: str, session=None, max_pages: int = 400) -> pd.DataFrame:
    s = session or requests.Session()
    rows, off = [], 0
    for _ in range(max_pages):
        body = {"limit": PAGE, "offset": off,
                "dateRangeFilters": [{"fieldName": "weekStartDate", "startDate": week, "endDate": week}],
                "compareFilters": [{"compareType": "EQUAL", "fieldName": "summaryTypeCode", "fieldValue": code}]}
        for k in range(4):
            r = s.post(FINRA_URL, json=body, headers={**UA, "Accept": "application/json"}, timeout=120)
            if r.status_code == 429 or r.status_code >= 500:
                time.sleep(5 * (k + 1))
                continue
            r.raise_for_status()
            break
        js = r.json() if r.text.strip() else []
        if not js:
            break
        rows.extend(js)
        if len(js) < PAGE:
            break
        off += PAGE
        time.sleep(.5)
    return pd.DataFrame(rows)


def summarize(raw: pd.DataFrame) -> pd.DataFrame:
    """原始逐家明细 → 每只股票每周一行。"""
    if raw.empty:
        return pd.DataFrame()
    sym, wk, qty = _col(raw, "issueSymbolIdentifier"), _col(raw, "weekStartDate"), _col(raw, "ShareQuantity")
    cnt, firm = _col(raw, "TradeCount"), _col(raw, "ParticipantName") or _col(raw, "MPID")
    if not (sym and wk and qty):
        raise ValueError(f"FINRA 返回字段变了：{list(raw.columns)[:15]}")
    d = pd.DataFrame({"week": pd.to_datetime(raw[wk]), "ticker": raw[sym].astype(str),
                      "qty": pd.to_numeric(raw[qty], errors="coerce").fillna(0),
                      "cnt": pd.to_numeric(raw[cnt], errors="coerce").fillna(0) if cnt else 0.0,
                      "firm": raw[firm].astype(str) if firm else "?"})
    d = d[d["ticker"].str.fullmatch(r"[A-Z.]{1,6}")]
    g = d.groupby(["week", "ticker"])
    out = g.agg(暗池股数=("qty", "sum"), 暗池笔数=("cnt", "sum"), 暗池家数=("firm", "nunique"))
    top = d.sort_values("qty", ascending=False).groupby(["week", "ticker"]).head(3)
    t1 = top.groupby(["week", "ticker"]).head(1).set_index(["week", "ticker"])
    out["最大暗池"] = t1["firm"]
    out["最大暗池占比"] = t1["qty"] / out["暗池股数"].replace(0, np.nan)
    out["前三家占比"] = top.groupby(["week", "ticker"])["qty"].sum() / out["暗池股数"].replace(0, np.nan)
    out["平均每笔股数"] = out["暗池股数"] / out["暗池笔数"].replace(0, np.nan)
    return out.reset_index()


def latest_table(hist: pd.DataFrame) -> pd.DataFrame:
    h = hist.sort_values("week")
    h["前8周均值"] = h.groupby("ticker")["暗池股数"].transform(lambda s: s.shift(1).rolling(8, min_periods=4).mean())
    h["相比前8周"] = h["暗池股数"] / h["前8周均值"] - 1
    last = h.groupby("ticker").tail(1)
    return last.sort_values("暗池股数", ascending=False).round(4).reset_index(drop=True)


def main(argv: list[str]) -> int:
    out = Path(argv[0])
    prev = Path(argv[1]) if len(argv) > 1 and argv[1] else None
    weeks = int(argv[2]) if len(argv) > 2 else 26
    out.mkdir(parents=True, exist_ok=True)
    old = pd.read_parquet(prev) if prev and prev.exists() else pd.DataFrame()
    have = set(pd.to_datetime(old["week"]).dt.strftime("%Y-%m-%d")) if len(old) else set()
    mondays = pd.date_range(end=pd.Timestamp.today().normalize(), periods=weeks + 1, freq="W-MON")
    # 最近 5 周的数据可能分批公布（一级 2 周、其他 4 周），所以每次都重拉最近 5 周
    recent = {d.strftime("%Y-%m-%d") for d in mondays[-5:]}
    todo = [d.strftime("%Y-%m-%d") for d in mondays if d.strftime("%Y-%m-%d") not in have or d.strftime("%Y-%m-%d") in recent]
    s = requests.Session()
    new = []
    for w in todo:
        try:
            raw = fetch_week(w, s)
        except Exception as e:  # noqa: BLE001
            print(f"[暗池周] {w} 取数失败：{type(e).__name__} {str(e)[:120]}")
            continue
        sm = summarize(raw)
        print(f"[暗池周] {w}：原始 {len(raw)} 行 → {sm['ticker'].nunique() if len(sm) else 0} 只")
        if len(sm):
            new.append(sm)
    if not new and old.empty:
        print("[暗池周] 没有数据")
        return 0
    hist = pd.concat([old] + new, ignore_index=True) if new else old
    hist["week"] = pd.to_datetime(hist["week"])
    hist = hist.drop_duplicates(["week", "ticker"], keep="last")
    hist = hist[hist["week"] >= mondays[0] - pd.Timedelta(weeks=52)]
    hist.to_parquet(out / "darkpool_weekly.parquet", index=False, compression="zstd")
    d = ROOT / "data" / "darkpool_weekly"
    d.mkdir(parents=True, exist_ok=True)
    lt = latest_table(hist)
    lt.to_csv(d / "latest.csv", index=False)
    print(f"[暗池周] 全部 {hist['ticker'].nunique()} 只 × {hist['week'].nunique()} 周；最新一周 {lt['week'].max():%Y-%m-%d}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
