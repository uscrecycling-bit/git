"""V3.0 C01：SEC 季度时点基本面（TTM 口径）。需要 SEC_USER_AGENT；限速沿用 quant_lab/sec_edgar。

python scripts/build_fundamentals_q.py <输出目录> <交易日历.csv> [--members sp500_members.csv] [--focus data/valuation/focus.txt] [--previous 旧.parquet]
输出：fundamentals_q.parquet（全部）、fundamentals_q_focus.csv（重点股票）、fundamentals_q_report.json（覆盖率与失败清单）。
重点股票缺任何一只就不发布（返回 1），保留旧数据。💭 研究数据，不构成投资建议。"""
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
from quant_lab.valuation import sec_facts as sf  # noqa: E402

MAX_FAIL = 0.02


def universe(members: Path | None, focus: Path) -> tuple[list[str], list[str]]:
    f = [x.split("#")[0].strip().upper() for x in focus.read_text(encoding="utf-8").splitlines()]
    f = [x for x in f if x]
    allt = set(f)
    if members and members.is_file():
        m = pd.read_csv(members, parse_dates=["date"])
        for s in m.loc[m["date"] >= "2015-01-01", "tickers"].fillna(""):
            allt |= {x.strip().upper() for x in str(s).split(",") if x.strip()}
    return sorted(allt), f


def company(cik: int, sessions: pd.DatetimeIndex) -> pd.DataFrame:
    facts = se.fetch_company_facts_by_cik(cik)
    s = sf.snapshots(facts)
    if s.empty:
        return s
    raw = json.loads(se._get(f"https://data.sec.gov/submissions/CIK{int(cik):010d}.json"))
    meta = se.submission_metadata_by_cik(cik, set(s["accession"]))
    recent = raw.get("filings", {}).get("recent", {})
    s["entity"], s["cik"], s["sic"] = raw.get("name"), int(cik), raw.get("sic")
    s["accepted_at"] = [(meta.get(se._accession_key(a)) or {}).get("accepted_at") for a in s["accession"]]
    s["usable_from"] = [sf.usable_from(a, sessions) for a in s["accepted_at"]]
    s["earnings_8k"] = [sf.earnings_8k(recent, e, f) for e, f in zip(s["period_end"], s["filed"])]
    return s


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("out")
    ap.add_argument("sessions")
    ap.add_argument("--members")
    ap.add_argument("--focus", default=str(ROOT / "data" / "valuation" / "focus.txt"))
    ap.add_argument("--previous")
    a = ap.parse_args(argv)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    ses = pd.DatetimeIndex(pd.read_csv(a.sessions, parse_dates=["session"])["session"]).tz_localize(None).normalize()
    names, focus = universe(Path(a.members) if a.members else None, Path(a.focus))
    table = json.loads(se._get("https://www.sec.gov/files/company_tickers.json"))
    cik = {r["ticker"].upper().replace(".", "-"): int(r["cik_str"]) for r in table.values()}
    rows, fail, no_cik, empty, t0 = [], [], [], [], time.time()
    for i, t in enumerate(names):
        c = cik.get(t.replace(".", "-"))
        if c is None:
            no_cik.append(t)
            continue
        try:
            s = company(c, ses)
        except Exception as e:  # noqa: BLE001
            code = getattr(getattr(e, "response", None), "status_code", None)
            (empty if code == 404 else fail).append(t if code == 404 else {"ticker": t, "error": f"{type(e).__name__}: {str(e)[:160]}"})
            continue
        if s.empty:
            empty.append(t)
        else:
            rows.append(s.assign(ticker=t))
        if (i + 1) % 100 == 0:
            print(f"[季度基本面] {i + 1}/{len(names)}，{time.time() - t0:.0f} 秒", flush=True)
    d = pd.concat(rows, ignore_index=True) if rows else pd.DataFrame(columns=["ticker", *sf.COLUMNS])
    got = set(d["ticker"])
    miss = [t for t in focus if t not in got]
    bad = [f"重点股票没有数据：{'、'.join(miss)}"] if miss else []
    if len(fail) > MAX_FAIL * max(1, len(names) - len(no_cik)):
        bad.append(f"请求失败 {len(fail)} 家，超过 {MAX_FAIL:.0%}")
    if a.previous and Path(a.previous).is_file():
        old = pd.read_parquet(a.previous)
        keep = old[~old["ticker"].isin(got)]
        if len(keep):
            d = pd.concat([d, keep.assign(stale=True)], ignore_index=True)
        if d["ticker"].nunique() < 0.99 * old["ticker"].nunique():
            bad.append("覆盖率比上一版下降超过 1%")
    rep = {"generated_at": f"{pd.Timestamp.now(tz='UTC'):%Y-%m-%dT%H:%M:%SZ}", "requested": len(names), "with_data": len(got), "rows": len(d), "no_cik": no_cik, "no_companyfacts": empty,
           "failures": fail, "blocked": bad, "missing_accept_time": int(d["accepted_at"].isna().sum()) if len(d) else 0}
    (out / "fundamentals_q_report.json").write_text(json.dumps(rep, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(json.dumps({k: (v if not isinstance(v, list) else len(v)) for k, v in rep.items()}, ensure_ascii=False), bad)
    if len(d):
        for c in ("usable_from",):
            d[c] = pd.to_datetime(d[c])
        d.to_parquet(out / "fundamentals_q.parquet", index=False, compression="zstd")
        d[d["ticker"].isin(focus)].sort_values(["ticker", "filed"]).to_csv(out / "fundamentals_q_focus.csv", index=False)
    return 1 if bad else 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
