import pandas as pd

from quant_lab import insider_13f as sec
from quant_lab.sec_smart_money import FUNDS


def test_druckenmiller_and_berkshire_are_in_frozen_manager_set():
    assert FUNDS[1536411] == "Duquesne（德鲁肯米勒）"
    assert FUNDS[1067983] == "伯克希尔（巴菲特）"
    assert len(FUNDS) == 16


def test_quarterly_vote_requires_share_increase_at_filing_date():
    filings = pd.DataFrame([
        ("q0", 1536411, pd.Timestamp("2021-02-10"), pd.Period("2020Q4"), "CUSIP1", 100),
        ("q1", 1536411, pd.Timestamp("2021-05-12"), pd.Period("2021Q1"), "CUSIP1", 100),
        ("q1", 1536411, pd.Timestamp("2021-05-12"), pd.Period("2021Q1"), "CUSIP2", 50),
        ("q2", 1536411, pd.Timestamp("2021-08-12"), pd.Period("2021Q2"), "CUSIP1", 120),
        ("q2", 1536411, pd.Timestamp("2021-08-12"), pd.Period("2021Q2"), "CUSIP2", 50),
    ], columns=["ACCESSION_NUMBER", "CIK", "filed", "quarter", "CUSIP", "shares"])
    votes = sec.fund_votes(filings)
    assert votes["quarter"].tolist() == [pd.Period("2021Q1"), pd.Period("2021Q2")]
    assert votes["cusip"].tolist() == ["CUSIP2", "CUSIP1"]
    assert votes["filed"].tolist() == list(pd.to_datetime(["2021-05-12", "2021-08-12"]))


def test_consensus_signal_waits_for_third_fund_and_enters_after_filing():
    votes = pd.DataFrame({
        "filed": pd.to_datetime(["2024-05-10", "2024-05-13", "2024-05-14"]),
        "quarter": [pd.Period("2024Q1")] * 3,
        "ticker": ["A", "A", "A"], "fund": [1, 2, 3],
    })
    event = sec.consensus_events(votes)
    assert event.to_dict("records") == [{"filed": pd.Timestamp("2024-05-14"), "ticker": "A"}]
    sessions = pd.bdate_range("2024-05-13", "2024-05-17")
    entered = sec.next_entries(event, sessions)
    assert entered.entry.tolist() == [pd.Timestamp("2024-05-15")]


def test_cusip_mapping_must_be_public_and_effective_on_filing_date():
    votes = pd.DataFrame({"filed": pd.to_datetime(["2024-05-14"]), "quarter": [pd.Period("2024Q1")],
                          "fund": [1536411], "cusip": ["CUSIP1"]})
    mapping = pd.DataFrame({"cusip": ["CUSIP1"], "ticker": ["A"],
                            "valid_from": pd.to_datetime(["2020-01-01"]),
                            "known_on": pd.to_datetime(["2024-05-15"]),
                            "valid_to": pd.to_datetime([None])})
    assert sec.map_votes(votes, mapping).empty
    mapping["known_on"] = pd.Timestamp("2024-05-14")
    assert sec.map_votes(votes, mapping).ticker.tolist() == ["A"]
    mapping["valid_to"] = pd.Timestamp("2024-05-14")
    assert sec.map_votes(votes, mapping).empty

