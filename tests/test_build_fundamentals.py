import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import build_fundamentals as bf  # noqa: E402


def _fact(end, filed, val, start=None, form="10-K", accn="0000320193-24-000001"):
    d = {"end": end, "filed": filed, "val": val, "form": form, "accn": accn}
    if start:
        d["start"] = start
    return d


def test_events_use_filing_dates():
    facts = {"facts": {"us-gaap": {
        "NetIncomeLoss": {"units": {"USD": [_fact("2023-12-31", "2024-02-20", 100.0, "2023-01-01"),
                                            _fact("2024-12-31", "2025-02-18", 120.0, "2024-01-01", accn="0000320193-25-000001")]}},
        "Assets": {"units": {"USD": [_fact("2022-12-31", "2023-02-20", 900.0), _fact("2023-12-31", "2024-02-20", 1000.0),
                                     _fact("2024-12-31", "2025-02-18", 1100.0, accn="0000320193-25-000001")]}},
    }, "dei": {"EntityCommonStockSharesOutstanding": {"units": {"shares": [_fact("2024-12-31", "2025-02-18", 50.0, accn="0000320193-25-000001")]}}}}}
    metadata = {
        "000032019324000001": {"filed": "2024-02-20", "accepted_at": "2024-02-20T21:30:00Z", "period_end": "2023-12-31"},
        "000032019325000001": {"filed": "2025-02-18", "accepted_at": "2025-02-18T21:30:00Z", "period_end": "2024-12-31"},
    }
    sessions = pd.DatetimeIndex(["2024-02-20", "2024-02-21", "2025-02-18", "2025-02-19"])
    ev = bf.events_for(facts, metadata, sessions)
    assert set(ev["field"]) >= {"净利润", "资产增长", "股数"}
    assert ev["filed"].min().year >= 2024  # 不早于申报日
    assert set(ev.columns) == {"filed", "field", "value", "period_end", "accession", "accepted_at", "usable_from_session"}
    assert set(ev["usable_from_session"].dt.strftime("%Y-%m-%d")) == {"2024-02-21", "2025-02-19"}
    assert ev["accession"].notna().all()


def test_restatement_keeps_first_published_value_and_source():
    facts = {"facts": {"us-gaap": {
        "NetIncomeLoss": {"units": {"USD": [
            _fact("2023-12-31", "2024-02-20", 100.0, "2023-01-01", accn="0000320193-24-000001"),
            _fact("2023-12-31", "2025-02-18", 80.0, "2023-01-01", accn="0000320193-25-000001"),
        ]}},
        "Assets": {"units": {"USD": [
            _fact("2023-12-31", "2024-02-20", 1000.0, accn="0000320193-24-000001"),
            _fact("2024-12-31", "2025-02-18", 1100.0, accn="0000320193-25-000001"),
        ]}},
    }}}
    metadata = {
        "000032019324000001": {"filed": "2024-02-20", "accepted_at": "2024-02-20T21:30:00Z", "period_end": "2023-12-31"},
        "000032019325000001": {"filed": "2025-02-18", "accepted_at": "2025-02-18T21:30:00Z", "period_end": "2024-12-31"},
    }
    ev = bf.events_for(facts, metadata, pd.DatetimeIndex(["2024-02-21", "2025-02-19"]))
    net_income = ev[ev["field"].eq("净利润")]
    first = net_income[net_income["period_end"].eq(pd.Timestamp("2023-12-31"))].iloc[0]
    assert first["value"] == 100.0
    assert first["accession"] == "000032019324000001"


def test_missing_acceptance_timestamp_fails_closed():
    facts = {"facts": {"us-gaap": {
        "NetIncomeLoss": {"units": {"USD": [_fact("2023-12-31", "2024-02-20", 100.0, "2023-01-01")]}},
        "Assets": {"units": {"USD": [_fact("2023-12-31", "2024-02-20", 1000.0)]}},
    }}}
    metadata = {"000032019324000001": {"filed": "2024-02-20", "period_end": "2023-12-31"}}
    import pytest
    with pytest.raises(ValueError, match="acceptance timestamp unavailable"):
        bf.events_for(facts, metadata, pd.DatetimeIndex(["2024-02-21"]))


def test_after_close_friday_uses_calendar_next_session_across_holiday():
    facts = {"facts": {"us-gaap": {
        "NetIncomeLoss": {"units": {"USD": [_fact("2024-12-31", "2025-01-17", 100.0, "2024-01-01", accn="0000320193-25-000001")] }},
        "Assets": {"units": {"USD": [_fact("2024-12-31", "2025-01-17", 1000.0, accn="0000320193-25-000001")] }},
    }}}
    metadata = {"000032019325000001": {"filed": "2025-01-17", "accepted_at": "2025-01-17T22:00:00Z",
                                      "period_end": "2024-12-31"}}
    sessions = pd.DatetimeIndex(["2025-01-17", "2025-01-21"])  # Monday was MLK Day and omitted by the exchange calendar.
    ev = bf.events_for(facts, metadata, sessions)
    assert set(ev["usable_from_session"].dt.strftime("%Y-%m-%d")) == {"2025-01-21"}


def test_snapshot_fallback_preserves_old_events_and_marks_stale():
    previous = pd.DataFrame({"ticker": ["A", "A"], "filed": pd.to_datetime(["2024-02-01", "2025-02-01"]),
                             "period_end": pd.to_datetime(["2023-12-31", "2024-12-31"]),
                             "accession": ["a1", "a2"], "field": ["净利润", "净利润"], "value": [10., 12.]})
    fresh = pd.DataFrame({"ticker": ["B"], "filed": pd.to_datetime(["2025-02-01"]),
                          "period_end": pd.to_datetime(["2024-12-31"]), "accession": ["b1"],
                          "field": ["净利润"], "value": [20.], "accepted_at": ["2025-02-01T21:00:00Z"],
                          "usable_from_session": pd.to_datetime(["2025-02-03"])})
    merged = bf.merge_snapshots(fresh, previous, {"A"})
    assert set(merged.ticker) == {"A", "B"}
    assert merged.loc[merged.ticker.eq("A"), "stale"].all()
    assert not merged.loc[merged.ticker.eq("B"), "stale"].any()


def test_same_filing_keeps_each_period_and_latest_period_wins_asof():
    fresh = pd.DataFrame({"ticker": ["A", "A"], "filed": pd.to_datetime(["2025-02-01"] * 2),
                          "period_end": pd.to_datetime(["2023-12-31", "2024-12-31"]),
                          "accession": ["a1", "a2"], "field": ["现金流", "现金流"], "value": [10., 20.],
                          "accepted_at": ["2025-02-01T21:00:00Z"] * 2,
                          "usable_from_session": pd.to_datetime(["2025-02-03"] * 2)})
    merged = bf.merge_snapshots(fresh, pd.DataFrame(columns=["ticker", "filed", "field", "value"]), set())
    assert len(merged) == 2
    from quant_lab.extra_factors import _asof
    got = _asof(merged, "现金流", pd.DatetimeIndex(["2025-02-03"]), ["A"])
    assert got.iloc[0, 0] == 20.


def test_quality_gate_allows_small_noncore_failure_but_blocks_core_or_coverage_loss():
    universe = {f"T{i}" for i in range(200)} | {"A"}
    args = dict(input_tickers=universe, cik_tickers=universe,
                failure_tickers={"T199"}, core_tickers={"A"}, previous_tickers=set(), candidate_tickers=set())
    assert bf.quality_gate(**args) == []
    assert bf.quality_gate(**{**args, "failure_tickers": {"A"}})
    assert bf.quality_gate(**{**args, "failure_tickers": set(), "previous_tickers": {"X", "Y"},
                              "candidate_tickers": {"X"}})


def test_404_and_no_events_are_outside_true_failure_rate():
    # Mirrors the real 12-13 tally: no-CIK/404/no-events are reported separately;
    # only 55 of 3,760 mapped companyfacts requests count as true failures.
    universe = {f"T{i}" for i in range(3760)}
    failures = {f"T{i}" for i in range(55)}
    reasons = bf.quality_gate(input_tickers=universe, cik_tickers=universe,
                              failure_tickers=failures, core_tickers=set(),
                              previous_tickers=set(), candidate_tickers=universe)
    assert reasons == ["companyfacts/source failures 1.46% exceed 1.00%"]


def test_sec_404_classification_is_not_a_failure():
    class Response:
        status_code = 404
    class NotFound(Exception):
        response = Response()
    assert bf.sec_exception_category(NotFound()) == "not_found"
    assert bf.sec_exception_category(NotFound(), submissions=True) == "source_unmatched"
    assert bf.sec_exception_category(TimeoutError("timeout")) == "failure"



def _late_quarters_facts():
    """2010 年年报先披露全年 EPS，2009 各季度的数字到 2010 年季报才作为对比数出现（XBRL 刚开始时很常见）。"""
    def r(start, end, filed, val, accn, form):
        return {"start": start, "end": end, "filed": filed, "val": val, "accn": accn, "form": form}
    rows = [r("2009-01-01", "2009-12-31", "2010-02-20", 4.0, "0000000001-10-000001", "10-K")]
    qs = [("01-01", "03-31", "04-30"), ("04-01", "06-30", "07-30"), ("07-01", "09-30", "10-30")]
    for y in range(2010, 2014):
        for n, (a, b, f) in enumerate(qs):
            accn = f"0000000001-{y - 2000}-{n + 10:06d}"
            rows += [r(f"{y - 1}-{a}", f"{y - 1}-{b}", f"{y}-{f}", 0.9 + 0.1 * n + 0.07 * (y - 2010) ** 2, accn, "10-Q"),
                     r(f"{y}-{a}", f"{y}-{b}", f"{y}-{f}", 1.0 + 0.1 * n + 0.07 * (y - 2009) ** 2, accn, "10-Q")]
        rows.append(r(f"{y}-01-01", f"{y}-12-31", f"{y + 1}-02-20", 4.5 + 0.3 * (y - 2009) ** 2, f"0000000001-{y - 1999}-000001", "10-K"))
    return {"facts": {"us-gaap": {"EarningsPerShareDiluted": {"units": {"USD/shares": rows}}}}}, {x["accn"]: x["filed"] for x in rows}


def test_derived_events_use_the_accession_that_set_the_filing_date():
    from quant_lab import fundamentals_pit as fp

    facts, filed_of = _late_quarters_facts()
    q = fp.quarterly_eps(facts)
    q4 = q[q["end"] == "2009-12-31"].iloc[0]
    assert str(q4["filed"].date()) == "2010-10-30" and q4["accession"] == "0000000001-10-000012"
    s = fp.sue_events(q)
    assert len(s)
    for d in (q, s):
        for filed, acc in zip(d["filed"], d["accession"]):
            assert filed_of[acc] == str(filed.date())


def test_sue_accession_when_only_an_older_quarter_is_added():
    import pandas as pd
    from quant_lab import fundamentals_pit as fp

    ends = pd.date_range("2010-03-31", periods=12, freq="QE")
    q = pd.DataFrame({"end": ends, "filed": ends + pd.Timedelta(days=30), "val": [1, 1.1, 1.3, 1.2, 1.4, 1.7, 1.5, 1.9, 2.1, 1.8, 2.4, 2.2],
                      "accession": [f"a{i}" for i in range(12)]})
    q.loc[7, ["filed", "accession"]] = [ends[-1] + pd.Timedelta(days=60), "late"]
    s = fp.sue_events(q)
    last = s.iloc[-1]
    assert last["filed"] == ends[-1] + pd.Timedelta(days=60) and last["accession"] == "late" and last["period_end"] == ends[-1]


def test_failure_summary_groups_by_reason():
    import scripts.build_fundamentals as bf

    f = [{"ticker": t, "error_type": "ValueError", "error": f"filed date does not match XBRL: 00011{i}"} for i, t in enumerate("AB")]
    f.append({"ticker": "C", "error_type": "HTTPError", "error": "429 for url: https://x"})
    out = bf.failure_summary(f)
    assert out[0].startswith("2 家") and "A, B" in out[0] and len(out) == 2 and "https" not in out[1]


def test_company_with_revenue_but_no_cost_does_not_crash():
    from quant_lab import fundamentals_pit as fp

    row = {"start": "2020-01-01", "end": "2020-12-31", "filed": "2021-02-15", "val": 10.0, "form": "10-K", "accn": "a"}
    g = {"NetIncomeLoss": {"units": {"USD": [row]}}, "Revenues": {"units": {"USD": [row]}},
         "Assets": {"units": {"USD": [{**row, "start": None, "val": 100.0}]}}}
    out = fp.annual_events({"facts": {"us-gaap": g}})
    assert out["净利润"].dropna().tolist() == [10.0] and "盈利能力" not in out
