"""数据中心：全部股票的点时（PIT）基本面，按 SEC **申报日**入库（用户 2026-12-05：先做基本面和宏观长历史）。

来源：SEC companyfacts（XBRL，免费；需要 GitHub Secret SEC_USER_AGENT）。每家公司一次请求，限速每秒 < 10 次。
只保留派生后的事件，不存原始 JSON。同一期数字多次申报时只用第一次公布的（复用 quant_lab/fundamentals_pit）。

输出 fundamentals_pit.parquet（长表）：ticker, filed, field, value, period_end, accession,
accepted_at（SEC 原始披露时间）, usable_from_session（Alpaca 交易日历中披露日之后的首个交易日）
  field：净利润、盈利能力、应计质量、资产增长（年度）；SUE、EPS（季度）；股数（dei）
用法：python scripts/build_fundamentals.py <historical_tickers.csv> <输出目录> <alpaca_sessions.csv>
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
    if path.suffix == ".csv":
        return sorted(pd.read_csv(path, usecols=["ticker"])["ticker"].dropna().astype(str).str.upper().unique())
    return [ln.strip().upper() for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip() and not ln.startswith("#")]


def events_for(facts: dict, submission_metadata: dict[str, dict], sessions: pd.DatetimeIndex) -> pd.DataFrame:
    """一家公司的全部 PIT 事件 → 长表，并保留 SEC 来源及保守可用交易日。"""
    from quant_lab import fundamentals_pit as fp

    parts = []
    a = fp.annual_events(facts)
    if not a.empty:
        parts.append(a.melt(id_vars=["filed", "period_end", "accession"], var_name="field", value_name="value").dropna(subset=["value"]))
    q = fp.quarterly_eps(facts)
    if not q.empty:
        if {"filed", "val"} <= set(q.columns):
            parts.append(q[["filed", "end", "accession", "val"]].rename(columns={"end": "period_end", "val": "value"}).assign(field="EPS季度"))
        s = fp.sue_events(q)
        if not s.empty and {"filed", "period_end", "accession", "SUE"} <= set(s.columns):
            parts.append(s[["filed", "period_end", "accession", "SUE"]].rename(columns={"SUE": "value"}).assign(field="SUE"))
    sh = fp.shares_events(facts)
    if not sh.empty:
        parts.append(sh[["filed", "period_end", "accession", "shares"]].rename(columns={"shares": "value"}).assign(field="股数"))
    columns = ["filed", "period_end", "accession", "field", "value", "accepted_at", "usable_from_session"]
    if not parts:
        return pd.DataFrame(columns=columns)
    out = pd.concat(parts, ignore_index=True)
    out["filed"] = pd.to_datetime(out["filed"])
    sessions = pd.DatetimeIndex(pd.to_datetime(sessions)).normalize().unique().sort_values()
    provenance = []
    for filed, period_end, accession in out[["filed", "period_end", "accession"]].itertuples(index=False, name=None):
        if pd.isna(accession):
            raise ValueError(f"SEC XBRL event {filed.date()} / {period_end.date()} has no accession source")
        accession = str(accession).replace("-", "")
        metadata = submission_metadata.get(accession)
        if metadata is None or not metadata.get("accepted_at"):
            raise ValueError(f"SEC acceptance timestamp unavailable for accession {accession}")
        accepted = pd.Timestamp(metadata["accepted_at"])
        if accepted.tzinfo is None:
            raise ValueError(f"SEC acceptance timestamp lacks timezone: {accession}")
        accepted_date = accepted.tz_convert("America/New_York").normalize().tz_localize(None)
        usable = sessions[sessions > accepted_date]
        if len(usable) == 0:
            raise ValueError(f"Alpaca calendar has no next session after {accepted_date.date()}")
        if pd.Timestamp(metadata.get("filed")).normalize() != filed.normalize():
            raise ValueError(f"SEC filed date does not match XBRL: {accession}")
        provenance.append({"accepted_at": accepted.isoformat(), "usable_from_session": usable[0]})
    out = pd.concat([out.reset_index(drop=True), pd.DataFrame(provenance)], axis=1)
    out["accession"] = out["accession"].astype(str).str.replace("-", "", regex=False)
    return out[columns]


def main(argv: list[str]) -> int:
    from quant_lab import sec_edgar as se

    if len(argv) != 3:
        raise SystemExit("用法: build_fundamentals.py <historical_tickers.csv> <输出目录> <alpaca_sessions.csv>")
    src, out, sessions_path = Path(argv[0]), Path(argv[1]), Path(argv[2])
    out.mkdir(parents=True, exist_ok=True)
    tickers = tickers_from(src)
    sessions = pd.DatetimeIndex(pd.read_csv(sessions_path, parse_dates=["session"])["session"])
    if sessions.tz is not None:
        sessions = sessions.tz_convert("America/New_York").tz_localize(None)
    sessions = sessions.normalize()
    if sessions.empty or not sessions.is_monotonic_increasing or sessions.has_duplicates:
        raise ValueError("Alpaca session calendar is empty, unsorted, or duplicated")
    table = json.loads(se._get("https://www.sec.gov/files/company_tickers.json"))
    cik = {r["ticker"].upper().replace(".", "-"): int(r["cik_str"]) for r in table.values()}
    rows, done, miss, failures, unmapped, unsupported = [], 0, 0, [], [], []
    t0 = time.time()
    for i, t in enumerate(tickers):
        c = cik.get(t.upper())
        if c is None:
            miss += 1
            unmapped.append(t)
            continue
        try:
            facts = se.fetch_company_facts_by_cik(c)
        except Exception as exc:  # noqa: BLE001  SEC 404 = 当前无 companyfacts（ETF/外国发行人等）
            status = getattr(getattr(exc, "response", None), "status_code", None)
            if status == 404:
                unsupported.append({"ticker": t, "cik": c, "reason": "companyfacts_not_found"})
                continue
            failures.append({"ticker": t, "cik": c, "error_type": type(exc).__name__, "error": str(exc)[:300]})
            continue
        try:
            required = se.accession_numbers(facts)
            metadata = se.submission_metadata_by_cik(c, required)
            missing = required - metadata.keys()
            if missing:
                raise ValueError(f"SEC submissions metadata missing for {len(missing)} accessions")
            ev = events_for(facts, metadata, sessions)
        except Exception as exc:  # noqa: BLE001  不完整批次必须失败，不得覆盖正式快照
            failures.append({"ticker": t, "cik": c, "error_type": type(exc).__name__, "error": str(exc)[:300]})
            continue
        if len(ev):
            rows.append(ev.assign(ticker=t))
            done += 1
        if i % 500 == 0:
            print(f"[基本面] {i}/{len(tickers)}，{time.time() - t0:.0f} 秒", flush=True)
    report = {"status": "fail" if failures else "pass", "input_tickers": len(tickers),
              "companies_with_data": done, "unmapped_ticker_count": miss, "unmapped_tickers": unmapped,
              "unsupported_companyfacts_count": len(unsupported), "unsupported_companyfacts": unsupported,
              "failed_company_count": len(failures), "failures": failures,
              "calendar_source": "Alpaca official market calendar", "session_count": len(sessions)}
    (out / "fundamentals_collection_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    if failures:
        print(f"[基本面] 批次失败：{len(failures)} 家采集/来源验证失败；未写入候选快照，详情见 fundamentals_collection_report.json")
        return 1
    columns = ["ticker", "filed", "period_end", "accession", "field", "value", "accepted_at", "usable_from_session"]
    x = pd.concat(rows, ignore_index=True) if rows else pd.DataFrame(columns=columns)
    x = x[[*columns]].sort_values(["ticker", "filed", "period_end", "accession", "field"])
    x["value"] = x["value"].astype("float64")
    x.to_parquet(out / "fundamentals_pit.parquet", index=False, compression="zstd")
    print(f"[基本面] 有数据 {done} 只，无 CIK {miss}；共 {len(x)} 条保留来源的事件 → fundamentals_pit.parquet")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
