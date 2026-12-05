import json
import pandas as pd

from quant_lab import full_report_calibration as cal, report_evidence as evidence


def test_separate_calibration_never_uses_joint_or_future_rows(tmp_path):
    p = tmp_path / "cal.json"
    row = {"samples": 120, "dates": 60, "mean_excess": .03, "newey_west_t": 4}
    p.write_text(json.dumps({"schema": 1, "source": "alpaca_sip", "as_of": "2026-12-04",
                              "validation": {"1/1/0/1": {"5": row}},
                              "standalone": {"validation": {"技术面": {"1": {"5": row}}}}}), encoding="utf-8")
    assert cal.pillar_history(p, "技术面", 1, "2026-12-04") == [(5, row)]
    assert cal.pillar_history(p, "技术面", 1, "2026-12-03") == []
    assert cal.pillar_history(p, "期权面", 1, "2026-12-04") == []


def test_sec_effective_date_strictly_before_report_and_future_does_not_change_past():
    def fact(value, end, filed):
        return {"start":"2024-01-01", "end":end, "filed":filed, "val":value, "form":"10-K"}
    facts = {"facts": {"us-gaap": {"NetIncomeLoss": {"units": {"USD": [
        fact(100, "2024-12-31", "2025-02-04"), fact(1e6, "2024-12-31", "2025-02-05")]}}}}}
    tables = evidence.fundamental_tables(facts)
    assert pd.isna(evidence.metrics_at(tables, "2025-02-04", 10)["period"])
    assert evidence.metrics_at(tables, "2025-02-05", 10)["period"] == pd.Timestamp("2024-12-31")


def test_funds_require_same_window_positive_turnover():
    d = pd.DataFrame({"大单净买": [2.]*15, "成交额": [100.]*15})
    assert evidence.flow_ratios(d) == {5: .02, 15: .02}
    d.loc[8, "成交额"] = 0
    assert pd.isna(evidence.flow_ratios(d)[15])


def test_form4_excludes_same_day_filing(monkeypatch):
    seen = []
    monkeypatch.setattr(evidence, "issuer_cik", lambda t: 123)
    monkeypatch.setattr(evidence.sec_edgar, "list_filings", lambda cik: pd.DataFrame({
        "filingDate": pd.to_datetime(["2026-12-04", "2026-12-03"]), "xml_url": ["future", "known"]
    }))
    monkeypatch.setattr(evidence.sec_edgar, "_get", lambda url: seen.append(url) or b"<form/>")
    monkeypatch.setattr(evidence.sec_edgar, "parse_form4", lambda xml: pd.DataFrame({
        "isDirector":[True], "isOfficer":[False], "code":["P"], "shares":[3.], "price":[5.]
    }))
    assert evidence.insider_summary("X", "2026-12-04") == ({"P": 15., "S": 0.}, 1, 1)
    assert seen == ["known"]


def test_new_pillar_columns_cannot_change_existing_combination():
    import runpy
    from pathlib import Path

    study = runpy.run_path(str(Path(__file__).resolve().parents[1] / "examples/46_full_report_calibration.py"))
    x = pd.DataFrame({"tech":[1], "money":[None], "mood":[0], "option":[-1], "fundamental":[1], "market":[1]})
    assert study["joint_keys"](x) == ["1/NA/0/1"]
