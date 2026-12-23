"""数据中心：全部股票的点时（PIT）基本面，按 SEC **申报日**入库（用户 2026-12-05：先做基本面和宏观长历史）。

来源：SEC companyfacts（XBRL，免费；需要 GitHub Secret SEC_USER_AGENT）。每家公司一次请求，限速每秒 < 10 次。
只保留派生后的事件，不存原始 JSON。同一期数字多次申报时只用第一次公布的（复用 quant_lab/fundamentals_pit）。

输出 fundamentals_pit.parquet（长表）：ticker, filed, field, value, period_end, accession,
accepted_at（SEC 原始披露时间）, usable_from_session（Alpaca 交易日历中披露日之后的首个交易日）
  field：净利润、盈利能力、应计质量、资产增长（年度）；SUE、EPS（季度）；股数（dei）
         + 选股大师用（2026-12-06）：营业利润、营收、经营现金流、总资产、流动资产/负债、有息负债、现金、固定资产、股东权益、EPS年、稀释股数、F分数、F项数、EPS3年增速
用法：python scripts/build_fundamentals.py <historical_tickers.csv> <输出目录> <alpaca_sessions.csv> [--previous <previous.parquet>] [--core-tickers <core.txt>]
💭 研究数据，不构成投资建议。
"""
from __future__ import annotations

import argparse
import json
import re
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
        df = pd.read_csv(path)
        cols_lower = {str(c).strip().lower(): c for c in df.columns}
        if "ticker" in cols_lower:
            col = df[cols_lower["ticker"]]
        elif df.shape[1] == 1:
            # 兼容无表头的单列后备股票清单（如 fundamentals-macro.yml 回退 data/kline 名单）
            col = pd.read_csv(path, header=None).iloc[:, 0]
        else:
            raise ValueError(f"CSV 缺少 ticker 列：{list(df.columns)}")
        cleaned = col.dropna().astype(str).str.strip().str.upper()
        return sorted(cleaned[cleaned != ""].unique())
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
    m = fp.master_events(facts)  # 选股大师原始数 / 派生指标，含最新输入来源日期
    if not m.empty:
        parts.append(m)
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


CORE_TICKERS = {"AAPL", "MSFT", "GOOGL", "AMZN", "META", "NVDA", "TSLA"}
MAX_FAILURE_RATE = 0.01
PIT_COLUMNS = ["ticker", "filed", "period_end", "accession", "field", "value",
               "accepted_at", "usable_from_session", "stale"]


def merge_snapshots(fresh: pd.DataFrame, previous: pd.DataFrame, stale_tickers: set[str]) -> pd.DataFrame:
    """Keep last published rows for unresolved names and explicitly mark them stale."""
    fresh = fresh.copy()
    if not fresh.empty:
        fresh["stale"] = False
    old = previous.loc[previous["ticker"].astype(str).str.upper().isin(stale_tickers)].copy()
    for col in PIT_COLUMNS:
        if col not in old:
            old[col] = pd.NaT if col in {"filed", "period_end", "usable_from_session"} else pd.NA
    if not old.empty:
        old["ticker"] = old["ticker"].astype(str).str.upper()
        old["stale"] = True
        old = old[PIT_COLUMNS]
    if fresh.empty and old.empty:
        return pd.DataFrame(columns=PIT_COLUMNS)
    out = pd.concat([fresh.reindex(columns=PIT_COLUMNS), old], ignore_index=True)
    # A single filing date can disclose multiple fiscal periods. Keep them all;
    # accession prevents colliding amendments with otherwise identical keys.
    return out.drop_duplicates(["ticker", "filed", "period_end", "accession", "field"], keep="last").sort_values(
        ["ticker", "filed", "period_end", "accession", "field"], na_position="last")


def quality_gate(*, input_tickers: set[str], cik_tickers: set[str], failure_tickers: set[str],
                 core_tickers: set[str], previous_tickers: set[str], candidate_tickers: set[str],
                 max_failure_rate: float = MAX_FAILURE_RATE) -> list[str]:
    reasons = []
    rate = len(failure_tickers & cik_tickers) / max(1, len(cik_tickers))
    if rate > max_failure_rate:
        reasons.append(f"companyfacts/source failures {rate:.2%} exceed {max_failure_rate:.2%}")
    missing_core = core_tickers - input_tickers
    core_failures = (failure_tickers | missing_core) & core_tickers
    if core_failures:
        reasons.append("core ticker failures: " + ", ".join(sorted(core_failures)))
    if previous_tickers and len(candidate_tickers) < len(previous_tickers) * 0.99:
        reasons.append(f"ticker coverage fell from {len(previous_tickers)} to {len(candidate_tickers)}")
    return reasons


def failure_summary(failures: list[dict], top: int = 8) -> list[str]:
    """按原因归类（去掉具体编号和日期），日志里能直接看出为什么失败。"""
    groups: dict[str, list[str]] = {}
    for f in failures:
        key = f"{f['error_type']}: " + re.sub(r"\d[\d-]*", "#", f["error"].split(" for url")[0])[:120]
        groups.setdefault(key, []).append(f["ticker"])
    order = sorted(groups.items(), key=lambda x: -len(x[1]))
    return [f"{len(t)} 家｜{k}｜例：{', '.join(t[:6])}" for k, t in order[:top]]


def sec_exception_category(exc: Exception, *, submissions: bool = False) -> str:
    """Return a quality-report category; 404s are data absence, not API failures."""
    status = getattr(getattr(exc, "response", None), "status_code", None)
    if status == 404:
        return "source_unmatched" if submissions else "not_found"
    return "failure"


def main(argv: list[str]) -> int:
    from quant_lab import sec_edgar as se

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tickers")
    parser.add_argument("output_dir")
    parser.add_argument("sessions")
    parser.add_argument("--previous", required=True, help="previously published PIT snapshot; used as rollback/stale fallback")
    parser.add_argument("--sample", default="", help="诊断：只查这几只（逗号分隔，ALL = 全部），打印每只的结果，不生成候选快照")
    parser.add_argument("--core-tickers", help="one core ticker per line; defaults to the fixed P0 equity watchlist")
    args = parser.parse_args(argv)
    src, out, sessions_path, previous_path = map(Path, (args.tickers, args.output_dir, args.sessions, args.previous))
    out.mkdir(parents=True, exist_ok=True)
    candidate_path = out / "fundamentals_pit.parquet"
    candidate_path.unlink(missing_ok=True)
    if not previous_path.is_file():
        raise SystemExit(f"previous PIT snapshot missing; refusing to publish without fallback: {previous_path}")
    tickers = set(tickers_from(src))
    if args.sample and args.sample.strip().upper() != "ALL":
        tickers = {t.strip().upper() for t in args.sample.split(",") if t.strip()}
    core = (set(tickers_from(Path(args.core_tickers))) if args.core_tickers else CORE_TICKERS)
    previous = pd.read_parquet(previous_path)
    previous_tickers = set(previous["ticker"].astype(str).str.upper())
    sessions = pd.DatetimeIndex(pd.read_csv(sessions_path, parse_dates=["session"])["session"])
    if sessions.tz is not None:
        sessions = sessions.tz_convert("America/New_York").tz_localize(None)
    sessions = sessions.normalize()
    if sessions.empty or not sessions.is_monotonic_increasing or sessions.has_duplicates:
        raise ValueError("Alpaca session calendar is empty, unsorted, or duplicated")
    table = json.loads(se._get("https://www.sec.gov/files/company_tickers.json"))
    cik = {r["ticker"].upper().replace(".", "-"): int(r["cik_str"]) for r in table.values()}
    cik_tickers = {t for t in tickers if t in cik}
    rows, done, unmapped, unsupported, failures, no_events, source_unmatched = [], 0, [], [], [], [], []
    t0 = time.time()
    for i, t in enumerate(sorted(tickers)):
        c = cik.get(t)
        if c is None:
            unmapped.append(t)
            continue
        try:
            facts = se.fetch_company_facts_by_cik(c)
        except Exception as exc:  # noqa: BLE001  expected 404 has no companyfacts; transient failures are counted
            category = sec_exception_category(exc)
            if category == "not_found":
                unsupported.append(t)
            else:
                failures.append({"ticker": t, "cik": c, "error_type": type(exc).__name__, "error": str(exc)[:300]})
            continue
        try:
            required = se.accession_numbers(facts)
            metadata = se.submission_metadata_by_cik(c, required)
            missing = required - metadata.keys()
            if missing:
                # Acquisitions/reorganizations can leave a fact row referring
                # to a former CIK. Preserve the previous PIT history and report
                # the provenance gap separately; it is not a transport failure.
                source_unmatched.append({"ticker": t, "cik": c, "accessions": len(missing)})
                continue
            ev = events_for(facts, metadata, sessions)
        except Exception as exc:  # noqa: BLE001
            category = sec_exception_category(exc, submissions=True)
            if category == "source_unmatched":
                # A historical accession can belong to an acquired/former CIK;
                # absence in this issuer's submissions endpoint is a provenance
                # gap, not a failed collection request.
                source_unmatched.append({"ticker": t, "cik": c, "reason": "submissions_404"})
            else:
                failures.append({"ticker": t, "cik": c, "error_type": type(exc).__name__, "error": str(exc)[:300]})
            continue
        if len(ev):
            rows.append(ev.assign(ticker=t))
            done += 1
        else:
            no_events.append(t)
        if (i + 1) % 500 == 0:
            print(f"[基本面] {i+1}/{len(tickers)}，{time.time() - t0:.0f} 秒", flush=True)

    for line in failure_summary(failures):
        print("[基本面] 失败原因：" + line)
    if args.sample:
        for f in failures:
            print(f"[诊断] {f['ticker']} {f['error_type']}: {f['error'].split(' for url')[0]}")
        for f in source_unmatched:
            print("[诊断] 来源对不上：", f)
        print(f"[诊断] {len(tickers)} 只：成功 {done}，失败 {len(failures)}，来源对不上 {len(source_unmatched)}，无数据 {len(unsupported) + len(no_events)}；没有生成快照")
        return 0
    failure_tickers = {r["ticker"] for r in failures}
    # A current universe omission is not permission to erase previously published history.
    stale_tickers = (failure_tickers | set(unmapped) | set(unsupported) | set(no_events) |
                     {r["ticker"] for r in source_unmatched} | (previous_tickers - tickers))
    fresh = pd.concat(rows, ignore_index=True) if rows else pd.DataFrame(columns=PIT_COLUMNS)
    candidate = merge_snapshots(fresh, previous, stale_tickers)
    candidate_tickers = set(candidate["ticker"].astype(str).str.upper())
    reasons = quality_gate(input_tickers=tickers, cik_tickers=cik_tickers,
                           failure_tickers=failure_tickers, core_tickers=core,
                           previous_tickers=previous_tickers, candidate_tickers=candidate_tickers)
    failure_rate = len(set(r["ticker"] for r in failures) & cik_tickers) / max(1, len(cik_tickers))
    report = {
        "status": "fail" if reasons else ("pass_with_stale" if stale_tickers else "pass"),
        "input_ticker_count": len(tickers), "cik_mapped_ticker_count": len(cik_tickers),
        "companies_with_fresh_data": done, "failure_rate": failure_rate,
        "max_failure_rate": MAX_FAILURE_RATE, "core_tickers": sorted(core),
        "core_failures": sorted(failure_tickers & core), "failed_company_count": len(failures),
        "failures": failures, "unmapped_tickers": unmapped,
        "unsupported_companyfacts_tickers": unsupported, "no_current_events_tickers": no_events,
        "source_unmatched_accessions": source_unmatched,
        "stale_tickers": sorted(stale_tickers), "previous_ticker_coverage": len(previous_tickers),
        "candidate_ticker_coverage": len(candidate_tickers), "quality_gate_reasons": reasons,
        "calendar_source": "Alpaca official market calendar", "session_count": len(sessions),
    }
    (out / "fundamentals_collection_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    if reasons:
        print("[基本面] 发布闸门失败；没有写入候选快照，旧 Release 将保留。原因：" + "; ".join(reasons))
        return 1
    candidate["value"] = pd.to_numeric(candidate["value"], errors="coerce").astype("float64")
    candidate.to_parquet(candidate_path, index=False, compression="zstd")
    print(f"[基本面] 新鲜 {done} 家；保留旧事件并标 stale 的 {len(stale_tickers)} 家；覆盖 {len(previous_tickers)}→{len(candidate_tickers)}；候选 {len(candidate)} 条")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))

