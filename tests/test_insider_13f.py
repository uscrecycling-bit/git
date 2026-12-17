import pandas as pd

from quant_lab import insider_13f as sec


def test_form4_uses_filing_dates_and_distinct_buyers():
    events = pd.DataFrame({
        "ticker": ["A"] * 4,
        "filed": pd.to_datetime(["2024-01-04", "2024-01-05", "2024-01-06", "2024-05-12"]),
        "value": [20_000, 20_000, 5_000, 150_000],
        "owners": [frozenset({"a"}), frozenset({"a"}), frozenset({"b"}), frozenset({"z"})],
        "buys": [True] * 4,
    })
    sig = sec.insider_events(events)
    assert sig.filed.tolist() == list(pd.to_datetime(["2024-01-06", "2024-05-12"]))
    sessions = pd.bdate_range("2024-01-01", "2024-05-20")
    assert sec.next_entries(sig, sessions).entry.tolist() == list(pd.to_datetime(["2024-01-08", "2024-05-13"]))
    pd.testing.assert_frame_equal(sec.insider_events(events.iloc[:3]), sig.iloc[:1])


def test_third_fund_crosses_consensus_after_filing_only():
    rows = []
    for i in range(3):
        rows += [(f"a{i}", i, pd.Timestamp("2024-02-14"), pd.Period("2023Q4"), "ID", 10),
                 (f"b{i}", i, pd.Timestamp(f"2024-05-1{i}"), pd.Period("2024Q1"), "ID", 20)]
    holds = pd.DataFrame(rows, columns=["ACCESSION_NUMBER", "CIK", "filed", "quarter", "CUSIP", "shares"])
    votes = sec.fund_votes(holds)
    mapping = pd.DataFrame({"cusip": ["ID"], "ticker": ["A"],
                            "known_on": pd.to_datetime(["2024-04-01"]), "valid_from": pd.to_datetime(["2020-01-01"]),
                            "valid_to": pd.to_datetime([None])})
    assert sec.consensus_events(sec.map_votes(votes, mapping)).filed.tolist() == [pd.Timestamp("2024-05-12")]
    assert sec.consensus_events(sec.map_votes(votes.iloc[:2], mapping)).empty
    mapping["known_on"] = pd.Timestamp("2024-05-11")
    assert sec.consensus_events(sec.map_votes(votes, mapping)).empty


def test_13f_cohorts_use_actual_next_open_entry_and_exit_sessions():
    sessions = pd.DatetimeIndex([
        "2020-12-28", "2020-12-29", "2020-12-30", "2020-12-31",
        "2021-01-04", "2021-01-05", "2021-01-06", "2021-01-07", "2021-01-08",
    ])
    split = pd.Timestamp("2021-01-04")
    # Signal on the second-last 2020 session: entry is Dec 31, exit is Jan 4.
    signal = pd.Timestamp("2020-12-30")
    entry_idx = sessions.get_loc(pd.Timestamp("2020-12-31"))
    exit_idx = sessions.get_loc(pd.Timestamp("2021-01-04"))
    assert sec.cohort_for_trade(signal, entry_idx, exit_idx, sessions, split) is None
    # A trade whose next-open entry and actual exit both precede the split is discovery.
    exit_idx = sessions.get_loc(pd.Timestamp("2020-12-30"))
    entry_idx = sessions.get_loc(pd.Timestamp("2020-12-29"))
    signal = pd.Timestamp("2020-12-28")
    assert sec.cohort_for_trade(signal, entry_idx, exit_idx, sessions, split) == "discovery"
    # A trade entered after the split remains validation even after a later exit.
    signal = pd.Timestamp("2021-01-04")
    entry_idx = sessions.get_loc(pd.Timestamp("2021-01-05"))
    exit_idx = sessions.get_loc(pd.Timestamp("2021-01-08"))
    assert sec.cohort_for_trade(signal, entry_idx, exit_idx, sessions, split) == "validation"

