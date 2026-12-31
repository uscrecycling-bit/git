"""#454：六大机构持仓。全部用合成数据，不联网。"""
import io
import json
import zipfile
from datetime import date

import pytest
import requests

from quant_lab import institutional_13f as core
from quant_lab import institutional_collect as col
from quant_lab import sec_smart_money as sm
from scripts import institutional_watch as watch

Q2, Q3 = "2026-06-30", "2026-09-30"
PX = {"AAA000001": 100.0, "BBB000002": 50.0, "CCC000003": 20.0}
PRICES = {Q2: PX, Q3: PX}


def row(cusip, shares, px=None, put_call="", title="COM", issuer=None, share_type="SH"):
    return {"cusip": cusip, "issuer": issuer or f"{cusip[:3]} INC", "title": title, "value": shares * (px or PX.get(cusip, 10.0)), "shares": shares,
            "share_type": share_type, "put_call": put_call}


def filing(period, rows, acc=None, form="13F-HR", amendment="", cik=1536411, filed=None, inst="duquesne", **kw):
    filed = filed or {Q2: "2026-08-14", Q3: "2026-11-16"}[period]
    return {"inst": inst, "cik": cik, "period": period, "form": form, "amendment": amendment, "accession": acc or f"{cik}-{period}-{form}-{amendment}",
            "filed": filed, "accepted": filed + "T21:00:00.000Z", "entry_total": len(rows), "rows": rows, **kw}


BASE = [row("AAA000001", 1000), row("BBB000002", 1000), row("CCC000003", 1000)]


def actions(built, inst="duquesne", period=Q3):
    return {c["key"]: c["action"] for c in built["changes"] if c["inst"] == inst and c["period"] == period and c["action"] != "HOLD"}


def test_new_add_cut_exit_any_size_and_major_flag():
    cur = [row("AAA000001", 1001), row("BBB000002", 500), row("DDD000004", 10)]
    b = core.build([filing(Q2, BASE), filing(Q3, cur + [row("CCC000003", 1000)])], PRICES)
    assert actions(b) == {"AAA000001|EQ": "ADD", "BBB000002|EQ": "CUT", "DDD000004|EQ": "NEW"}
    assert {c["key"]: c["major"] for c in b["changes"]} == {"AAA000001|EQ": False, "BBB000002|EQ": True, "DDD000004|EQ": True, "CCC000003|EQ": False}


def test_missing_prior_quarter_is_not_all_new():
    b = core.build([filing(Q3, BASE)], PRICES)
    assert b["changes"] == [] and b["snapshots"][("duquesne", Q3)]["compare"] == "MISSING_PRIOR"


def test_unparsed_filing_blocks_comparison():
    bad = filing(Q2, [], acc="bad", error=True)
    assert core.build([bad, filing(Q3, BASE)], PRICES)["changes"] == []
    late = filing(Q2, [], acc="late", form="13F-HR/A", filed="2026-11-16", error=True)
    b = core.build([filing(Q2, BASE), late, filing(Q3, BASE[:1])], PRICES)
    assert b["changes"] == [] and b["snapshots"][("duquesne", Q3)]["compare"] == "INCOMPLETE"


def test_restatement_replaces_new_holdings_adds_and_duplicates_ignored():
    first = filing(Q3, BASE, acc="a")
    restated = filing(Q3, BASE[:2], acc="b", form="13F-HR/A", amendment="RESTATEMENT", filed="2026-11-20")
    extra = filing(Q3, [row("DDD000004", 7)], acc="c", form="13F-HR/A", amendment="NEW HOLDINGS", filed="2026-11-25")
    s = core.effective_snapshot([extra, first, restated, dict(first)])
    assert [r["cusip"] for r in s["rows"]] == ["AAA000001", "BBB000002", "DDD000004"] and s["last"]["accession"] == "c" and s["complete"]
    unknown = filing(Q3, BASE, acc="d", form="13F-HR/A", filed="2026-11-26")
    assert not core.effective_snapshot([first, unknown])["complete"]


def test_late_supplement_prevents_false_new_position():
    """Pershing 实例：Q2 的自家股票 11-16 才补报，漏掉补充申报会误报新建仓。"""
    own = row("OWN000009", 500)
    fs = [filing(Q2, BASE), filing(Q3, BASE + [own])]
    assert actions(core.build(fs, PRICES)) == {"OWN000009|EQ": "NEW"}
    fs.append(filing(Q2, [own], form="13F-HR/A", amendment="NEW HOLDINGS", filed="2026-11-16"))
    assert actions(core.build(fs, PRICES)) == {}


def test_units_checked_against_prices_not_assumed():
    k = [{**r, "value": r["value"] / 1000} for r in BASE]
    s = core.build([filing(Q3, k)], PRICES)["snapshots"][("duquesne", Q3)]
    assert s["unit"]["unit"] == "USD_THOUSANDS" and s["holdings"]["AAA000001|EQ"]["value"] == 100_000
    s = core.build([filing(Q3, k)], {})["snapshots"][("duquesne", Q3)]
    assert s["unit"]["unit"] == "UNVERIFIED" and s["holdings"]["AAA000001|EQ"]["value"] is None
    odd = [{**r, "value": r["value"] / 50} for r in BASE]
    assert core.build([filing(Q3, odd)], PRICES)["snapshots"][("duquesne", Q3)]["unit"]["scale"] is None


def test_options_separate_from_stock_and_from_each_other():
    prev = BASE + [row("AAA000001", 200, put_call="Call"), row("AAA000001", 300, put_call="Put")]
    b = core.build([filing(Q2, prev), filing(Q3, BASE + [row("AAA000001", 100, put_call="CALL")])], PRICES)
    assert actions(b) == {"AAA000001|CALL": "CUT", "AAA000001|PUT": "EXIT"}
    assert core.counts(b["changes"], False)["CUT"] == 0 and core.counts(b["changes"], True)["CUT"] == 1
    assert "退出披露" in core.alert_text(b["changes"][-1:], [], "https://x") and "标的股" in core.alert_text(b["changes"][-1:], [], "https://x")


def test_split_adjusted_with_price_evidence_else_review():
    prev, cur = BASE + [row("SPL000005", 100, 1000)], BASE + [row("SPL000005", 1200, 100)]
    adj = {Q2: {"SPL000005": 100.0}, Q3: {"SPL000005": 100.0}}
    c = next(c for c in core.build([filing(Q2, prev), filing(Q3, cur)], PRICES, adj)["changes"] if c["cusip"] == "SPL000005")
    assert (c["action"], c["shares_prev"], c["split_factor"], round(c["chg_pct"])) == ("ADD", 1000, 10, 20)
    assert actions(core.build([filing(Q2, prev), filing(Q3, cur)], PRICES)) == {"SPL000005|EQ": "REVIEW"}


def test_cusip_change_is_not_exit_plus_new():
    prev, cur = BASE + [row("OLD000006", 100, issuer="Acme Inc")], BASE + [row("NEW000007", 100, issuer="ACME INC")]
    b = core.build([filing(Q2, prev), filing(Q3, cur)], PRICES)
    assert actions(b) == {} and "CUSIP 由" in next(c for c in b["changes"] if c["cusip"] == "NEW000007")["note"]


def test_title_wording_change_and_split_rows_are_same_security():
    cur = [row("AAA000001", 400, title="COM SHS"), row("AAA000001", 600), *BASE[1:]]
    assert actions(core.build([filing(Q2, BASE), filing(Q3, cur)], PRICES)) == {}


def test_entity_change_never_compared():
    kw = {"inst": "pershing"}
    b = core.build([filing("2026-03-31", BASE, cik=1336528, filed="2026-05-15", **kw), filing(Q2, BASE[:1] * 1 + BASE[1:], cik=2026053, **kw)],
                   {**PRICES, "2026-03-31": PX})
    assert b["changes"] == [] and b["snapshots"][("pershing", Q2)]["compare"] == "ENTITY_CHANGED"


def test_consensus_needs_two_institutions_and_keeps_options_apart():
    two = {"inst": "appaloosa", "cik": 1656456}
    b = core.build([filing(Q2, BASE), filing(Q3, BASE + [row("DDD000004", 9)]), filing(Q2, BASE, **two),
                    filing(Q3, BASE + [row("DDD000004", 5), row("DDD000004", 5, put_call="Put")], **two)], PRICES)
    got = core.consensus(b["changes"], Q3)
    assert [(e["cusip"], e["group"], len(e["up"])) for e in got] == [("DDD000004", "EQ", 2)]


COVER = b"""<edgarSubmission xmlns="u"><formData><coverPage><reportType>13F HOLDINGS REPORT</reportType><amendmentInfo><amendmentType>NEW HOLDINGS</amendmentType>
</amendmentInfo></coverPage><summaryPage><tableEntryTotal>1</tableEntryTotal><tableValueTotal>1000</tableValueTotal></summaryPage></formData></edgarSubmission>"""
TABLE = b"""<informationTable xmlns="u"><infoTable><nameOfIssuer>APPLE INC</nameOfIssuer><titleOfClass>COM</titleOfClass><cusip>37833100</cusip><value>1000</value>
<shrsOrPrnAmt><sshPrnamt>10</sshPrnamt><sshPrnamtType>SH</sshPrnamtType></shrsOrPrnAmt><putCall>Call</putCall></infoTable></informationTable>"""


def test_xml_parsing_and_bad_rows_rejected():
    assert col.parse_cover(COVER)["amendment"] == "NEW HOLDINGS" and col.parse_cover(COVER)["entry_total"] == 1
    r = col.parse_table(TABLE)[0]
    assert (r["cusip"], r["shares"], r["put_call"]) == ("037833100", 10, "Call")
    with pytest.raises(ValueError):
        col.parse_table(TABLE.replace(b"<value>1000</value>", b""))


class Resp:
    def __init__(self, code=200, js=None, content=b"", text=""):
        self.status_code, self._js, self.content, self.text = code, js, content, text

    def json(self):
        return self._js

    def raise_for_status(self):
        if self.status_code >= 400:
            raise requests.HTTPError(str(self.status_code))


def test_rate_limit_and_timeout_back_off(monkeypatch):
    monkeypatch.setenv("SEC_USER_AGENT", "test")
    waits, seq = [], [Resp(429), requests.Timeout(), Resp(200)]

    def get(*a, **k):
        x = seq.pop(0)
        if isinstance(x, Exception):
            raise x
        return x
    monkeypatch.setattr(sm.time, "sleep", waits.append)
    monkeypatch.setattr(sm.requests, "get", get)
    assert sm._get("https://x").status_code == 200 and [w for w in waits if w >= 1] == [2, 4]
    monkeypatch.setattr(sm.requests, "get", lambda *a, **k: Resp(404))
    with pytest.raises(requests.HTTPError):
        sm._get("https://x")


def test_ftd_uses_last_price_up_to_quarter_end():
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        z.writestr("f.txt", "SETTLEMENT DATE|CUSIP|SYMBOL|QUANTITY (FAILS)|DESCRIPTION|PRICE\n20260929|AAA000001|AAA|1|X|99\n20260930|AAA000001|AAA|1|X|100\n20261001|AAA000001|AAA|1|X|7\n")
    assert col.parse_ftd(buf.getvalue(), {"AAA000001"}, "20260930") == {"AAA000001": ["AAA", 100.0, "20260930"]}


def test_event_subject_distinguishes_own_stock():
    html = '<span class="companyName">ACME CORP (Subject) <acronym>CIK</acronym>: <a href="/cgi-bin/browse-edgar?action=getcompany&amp;CIK=0000012345">x</a>'
    assert col.event_subject(html) == ("ACME CORP", 12345) and col.event_subject("") == ("", None)


def test_psh_page_and_fact_sheet_gate():
    html = '<td>Dec 14, 2026</td><td>x</td><a href="https://assets.pershingsquareholdings.com/wp-content/uploads/2026/12/1/PSH-Fact-Sheet-November-2026-Website.pdf">PDF</a>'
    d = col.parse_psh_page(html)
    assert (d[0]["date"], d[0]["kind"]) == ("2026-12-14", "月报")
    names = ["Alcon Inc.", "Netflix, Inc.", "Uber Technologies, Inc.", "Visa Inc.", "Microsoft Corporation"]
    text = "Portfolio Company Holdings (7)\n" + "\n".join(names) + "\nBoard of Directors\n"
    assert col.parse_fact_sheet(text, {core._norm(x) for x in ("ALCON AG", "NETFLIX INC.", "UBER TECHNOLOGIES INC", "VISA INC", "MICROSOFT CORP")}) == names
    assert col.parse_fact_sheet(text, {"SOMETHINGELSE"}) == []


# ---------------------------------------------------------------- 整条流程

@pytest.fixture
def flow(tmp_path, monkeypatch):
    """假采集层：filings / errors 可在测试里改。"""
    env = {"filings": [filing(Q2, BASE), filing(Q3, BASE)], "errors": [], "sent": []}
    monkeypatch.setattr(watch.col, "collect_sec", lambda data, q: (json.loads(json.dumps(env["filings"])), [], list(env["errors"])))
    monkeypatch.setattr(watch.col, "collect_prices", lambda data, f: ({p: {c: ["", x, ""] for c, x in PX.items()} for p in (Q2, Q3)}, []))
    monkeypatch.setattr(watch.col, "collect_psh", lambda data, known: ({"docs": [], "sheets": {}}, []))
    monkeypatch.setattr(watch, "send_discord", lambda text, dry_run=True: env["sent"].append((dry_run, text)) or env.get("ok", True))
    env["run"] = lambda **k: watch.run(tmp_path, today=date(2026, 12, 31), **k)
    env["page"], env["state"] = tmp_path / "docs/institutional_holdings.json", tmp_path / "data/institutional_13f/state.json"
    return env


def test_baseline_silent_then_one_alert_then_dedup_after_restart(flow):
    assert flow["run"]() == 0 and flow["sent"] == []
    before = flow["page"].read_bytes(), flow["state"].read_bytes()
    assert flow["run"]() == 0 and (flow["page"].read_bytes(), flow["state"].read_bytes()) == before      # 无变化：文件一个字节都不改
    flow["filings"].append(filing(Q3, BASE + [row("DDD000004", 9)], acc="r", form="13F-HR/A", amendment="RESTATEMENT", filed="2026-12-01"))
    flow["run"]()
    assert len(flow["sent"]) == 1 and flow["sent"][0][0] is True and "新建仓：0 → 9 股" in flow["sent"][0][1]
    flow["run"]()
    assert len(flow["sent"]) == 1


def test_failed_send_is_retried(flow):
    flow["run"]()
    flow["filings"].append(filing(Q3, BASE + [row("DDD000004", 9)], acc="r", form="13F-HR/A", amendment="RESTATEMENT", filed="2026-12-01"))
    flow["ok"] = False
    flow["run"](send=True)
    flow["ok"] = True
    flow["run"](send=True)
    flow["run"](send=True)
    assert len(flow["sent"]) == 2 and all(not dry for dry, _ in flow["sent"])


def test_failure_keeps_last_valid_page_and_reports_once(flow):
    flow["run"]()
    good = json.loads(flow["page"].read_text())
    flow["filings"].append(filing(Q3, [], acc="x", form="13F-HR/A", filed="2026-12-02", error=True))
    flow["errors"] = ["Duquesne x：Timeout"]
    assert flow["run"]() == 1
    now = json.loads(flow["page"].read_text())
    assert now["rows"] == good["rows"] and now["institutions"][0]["stale"] is True
    for _ in range(10):
        flow["run"]()
    assert sum("连续失败" in t for _, t in flow["sent"]) == 1
    page = flow["page"].read_bytes()
    flow["filings"] = []
    flow["run"]()
    assert flow["page"].read_bytes() == page


def test_alert_fits_discord_and_states_what_is_left():
    cur = [row(f"Z{i:08d}", 100 + i) for i in range(80)]
    b = core.build([filing(Q2, BASE), filing(Q3, BASE + cur)], PRICES)
    text = core.alert_text([c for c in b["changes"] if c["action"] == "NEW"], [], watch.PAGE)
    assert len(text) <= 1900 and "还有" in text and "不构成投资建议" in text


def test_atomic_write_keeps_old_file(tmp_path):
    p = tmp_path / "a.json"
    col.write_json(p, {"a": 1})
    with pytest.raises(TypeError):
        col.write_json(p, {"a": object()})
    assert json.loads(p.read_text()) == {"a": 1} and list(tmp_path.iterdir()) == [p]


def test_fund_changes_normalises_units_and_counts_everything(monkeypatch):
    import pandas as pd
    fs = {"q2": filing(Q2, BASE), "q3": filing(Q3, BASE + [row(f"Z{i:08d}", 100) for i in range(9)])}
    fs = {k: {**f, "rows": [{**r, "value": r["value"] / 1000} for r in f["rows"]]} for k, f in fs.items()}
    rec = pd.DataFrame([{"form": "13F-HR", "reportDate": p, "accessionNumber": a, "filingDate": fs[a]["filed"], "acceptanceDateTime": ""} for a, p in (("q3", Q3), ("q2", Q2))])
    asked = []
    monkeypatch.setattr(sm, "submissions", lambda cik: (asked.append(cik) or "X", rec))
    monkeypatch.setattr(col, "fetch_filing", lambda cik, m: fs[m["accession"]])
    monkeypatch.setattr(col, "focus_prices", lambda root, ps: {p: {c: ["", x, ""] for c, x in PX.items()} for p in ps})
    c = sm.fund_changes(1336528)
    assert asked == [2026053] and c["总市值"] == 170_000 + 9 * 1000 and c["只数"]["新建仓"] == 9 and len(c["新建仓"]) == 6 and len(c["全部"]["新建仓"]) == 9
