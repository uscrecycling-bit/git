"""V3.0 C01：估值用的季度基本面（SEC companyfacts + submissions）。每次申报一行，按当时可见的数字算 TTM。

python scripts/build_valuation_fundamentals.py <代码清单> <输出目录> <交易日历.csv> [--focus]
  代码清单：CSV（tickers 列 / sp500_members 格式）或每行一个代码的文本
  输出：fundamentals_quarterly.parquet（或 --focus 时的 fundamentals_focus.csv）、collection_report.json
需要环境变量 SEC_USER_AGENT；SEC 限速由 quant_lab/sec_edgar.py 控制。只存派生数字，不存原始 JSON。💭 研究数据，不构成投资建议。"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from quant_lab import sec_edgar as se  # noqa: E402
from quant_lab.valuation import sec_quarterly as sq  # noqa: E402
from quant_lab.valuation import splits  # noqa: E402


def read_tickers(p: Path) -> list[str]:
    if p.suffix == ".csv":
        d = pd.read_csv(p)
        if {"date", "tickers"} <= set(d):
            d = d[pd.to_datetime(d["date"]) >= "2015-06-01"]
            return sorted({t for s in d["tickers"].dropna() for t in str(s).split(",") if t})
        return sorted(d.iloc[:, 0].dropna().astype(str).str.upper().unique())
    return sorted({t.strip().upper() for ln in p.read_text(encoding="utf-8").splitlines() for t in ln.split("#")[0].replace(",", " ").split() if t.strip()})


def submissions(cik: int, need: set[str]) -> tuple[dict, dict, list]:
    top = json.loads(se._get(f"https://data.sec.gov/submissions/CIK{cik:010d}.json"))
    meta = {r["accession"]: r for r in se._submission_records(top)}
    if need - meta.keys():
        meta = se.submission_metadata_by_cik(cik, need)
    r = top.get("filings", {}).get("recent", {})
    ann = [(d, a) for f, d, a, i in zip(r.get("form", []), r.get("filingDate", []), r.get("acceptanceDateTime", []), r.get("items", [])) if f == "8-K" and "2.02" in str(i)]
    return top, meta, sorted(ann)


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("tickers")
    ap.add_argument("out")
    ap.add_argument("sessions")
    ap.add_argument("--focus", action="store_true")
    ap.add_argument("--splits", action="store_true", help="同时存 Alpaca 拆股记录 splits.csv")
    a = ap.parse_args(argv)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    sess = pd.read_csv(a.sessions)
    sessions = pd.DatetimeIndex(pd.to_datetime(sess.iloc[:, 0])).normalize().unique().sort_values()
    horizon = sessions[-1]
    if horizon < pd.Timestamp.today().normalize() + pd.Timedelta(days=5):      # 日历只到今天时，补未来的工作日，供“下一交易日”使用
        sessions = sessions.union(pd.bdate_range(horizon + pd.Timedelta(days=1), periods=8))
    want = read_tickers(Path(a.tickers))
    table = json.loads(se._get("https://www.sec.gov/files/company_tickers.json"))
    cik = {r["ticker"].upper().replace(".", "-"): (int(r["cik_str"]), r["title"]) for r in table.values()}
    parts, rep, t0 = [], {"没有CIK": [], "失败": [], "没有可用数据": []}, time.time()
    for i, t in enumerate(want):
        c = cik.get(t.replace(".", "-"))
        if c is None:
            rep["没有CIK"].append(t)
            continue
        try:
            facts = se.fetch_company_facts_by_cik(c[0])
            need = {sq._norm(x["accn"]) for ns in ("us-gaap",) for con in facts.get("facts", {}).get(ns, {}).values() for u in con["units"].values() for x in u if x.get("form") in sq.PERIODIC + sq.OFFERING}
            top, meta, ann = submissions(c[0], need)
            d = sq.snapshots(facts, meta, sessions, ann)
        except Exception as e:  # noqa: BLE001  单家失败不影响其他公司，写进报告
            rep["失败"].append({"代码": t, "错误": f"{type(e).__name__}: {str(e)[:160]}"})
            continue
        if d.empty:
            rep["没有可用数据"].append(t)
            continue
        d.insert(0, "代码", t)
        parts.append(d.assign(公司=top.get("name") or c[1], CIK=c[0], SIC=top.get("sic"), 行业=top.get("sicDescription"), 交易所="、".join(x for x in top.get("exchanges", []) if x), 业务=sq.business_of(top.get("sic"))))
        if (i + 1) % 100 == 0:
            print(f"{i + 1}/{len(want)}，{time.time() - t0:.0f} 秒", flush=True)
    rep |= {"请求": len(want), "成功": len(parts)}
    ok = len(want) - len(rep["没有CIK"])
    rep["失败率"] = round(len(rep["失败"]) / max(ok, 1), 4)
    (out / "collection_report.json").write_text(json.dumps(rep, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(json.dumps({k: (v if not isinstance(v, list) else len(v)) for k, v in rep.items()}, ensure_ascii=False))
    if not parts or rep["失败率"] > 0.05:
        print("失败率超过 5% 或没有数据：不写文件，保留旧版")
        return 1
    d = pd.concat(parts, ignore_index=True)
    if a.focus:
        d = d[d["usable_from"] >= pd.Timestamp.today() - pd.DateOffset(years=7)]
        d.to_csv(out / "fundamentals_focus.csv", index=False, float_format="%.6g")
    else:
        d.to_parquet(out / "fundamentals_quarterly.parquet", index=False, compression="zstd")
    print(len(d), "行", d["代码"].nunique(), "家")
    if a.splits:
        x = splits.from_alpaca(sorted(d["代码"].unique()))
        x.to_csv(out / "splits.csv", index=False)
        print("拆股", len(x), "条", x["代码"].nunique(), "家，最早", x["除权日"].min() if len(x) else "—")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
