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
    text, shown = core.alert_text([{**b["changes"][-1], "id": "x", "url": "https://u"}], [], [], "https://x")
    assert "退出披露" in text and "标的股" in text and shown == {"x"}


def test_split_adjusted_with_price_evidence_else_review():
    prev, cur = BASE + [row("SPL000005", 100, 1000)], BASE + [row("SPL000005", 1200, 100)]
    adj = {Q2: {"SPL000005": 100.0}, Q3: {"SPL000005": 100.0}}
    c = next(c for c in core.build([filing(Q2, prev), filing(Q3, cur)], PRICES, adj)["changes"] if c["cusip"] == "SPL000005")
    assert (c["action"], c["shares_prev"], c["split_factor"], round(c["chg_pct"])) == ("ADD", 1000, 10, 20)
    assert actions(core.build([filing(Q2, prev), filing(Q3, cur)], PRICES)) == {"SPL000005|EQ": "REVIEW"}


def test_price_jump_needs_share_or_cusip_evidence():
    """2026Q3 REZI 实例：复权价跳 1.5 倍，股数没有拆；BN 2025Q4 是真的 3 拆 2。"""
    adj = {Q2: {"SPN000006": 20.0}, Q3: {"SPN000006": 20.0}}
    get = lambda n: next(c for c in core.build([filing(Q2, BASE + [row("SPN000006", 1000, 30)]), filing(Q3, BASE + [row("SPN000006", n, 20)])], PRICES, adj)["changes"]  # noqa: E731
                         if c["cusip"] == "SPN000006")
    c = get(100)
    assert (c["action"], c["shares_prev"], c["split_factor"]) == ("CUT", 1000, 1.0) and "复权价有跳变" in c["note"]
    assert get(1000)["action"] == "HOLD" and get(1200)["action"] == "REVIEW" and get(2500)["action"] == "REVIEW"
    assert (get(1500)["action"], get(1500)["split_factor"]) == ("HOLD", 1.5)
    assert core.judge_split(12, 10, False) == ("SPLIT", 10) and core.judge_split(0.4, 0.1, True) == ("SPLIT", 0.1) and core.judge_split(1, 2, False)[0] == "RAW"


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
TABLE = b"""<informationTable xmlns="u"><infoTable><nameOfIssuer>APPLE INC</nameOfIssuer><titleOfClass>COM</titleOfClass><cusip>037833100</cusip><value>1000</value>
<shrsOrPrnAmt><sshPrnamt>10</sshPrnamt><sshPrnamtType>SH</sshPrnamtType></shrsOrPrnAmt><putCall>Call</putCall></infoTable></informationTable>"""


def test_xml_parsing():
    c, r = col.parse_cover(COVER), col.parse_table(TABLE)[0]
    assert (c["amendment"], c["entry_total"], c["value_total"]) == ("NEW HOLDINGS", 1, 1000)
    assert (r["cusip"], r["shares"], r["put_call"]) == ("037833100", 10, "CALL")


@pytest.mark.parametrize("old,new", [
    (b"<cusip>037833100</cusip>", b""), (b"<cusip>037833100</cusip>", b"<cusip></cusip>"), (b"037833100", b"37833100"), (b"037833100", b"000000000"),
    (b"037833100", b"03783310!"), (b"<value>1000</value>", b""), (b"<value>1000</value>", b"<value>NaN</value>"), (b"<value>1000</value>", b"<value>inf</value>"),
    (b"<value>1000</value>", b"<value>-5</value>"), (b"<sshPrnamt>10</sshPrnamt>", b"<sshPrnamt>1e999</sshPrnamt>"), (b"<putCall>Call</putCall>", b"<putCall>Straddle</putCall>"),
    (b"<sshPrnamtType>SH</sshPrnamtType>", b"")])
def test_bad_rows_reject_whole_filing(old, new):
    assert old in TABLE
    with pytest.raises(ValueError):
        col.parse_table(TABLE.replace(old, new))


def test_cover_count_and_value_must_agree():
    ok = {"rows": [{"value": 10.0}, {"value": 20.0}], "entry_total": 2, "value_total": 31.0}
    col.check_totals(ok)                                                     # 每行四舍五入差 1 以内
    for bad in ({"entry_total": 3}, {"value_total": 40.0}, {"rows": []}):
        with pytest.raises(ValueError):
            col.check_totals({**ok, **bad})
    with pytest.raises(ValueError):
        col.parse_cover(COVER.replace(b"<tableValueTotal>1000</tableValueTotal>", b""))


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


def party(name, role, cik):
    return (f'<span class="companyName">{name} ({role})\n <acronym title="Central Index Key">CIK</acronym>: '
            f'<a href="/cgi-bin/browse-edgar?action=getcompany&amp;CIK={cik:010d}&amp;type=SCHEDULE">{cik:010d} (see all company filings)</a></span>')


def test_13d_identity_filer_subject_unknown():
    own = {1067983}
    status = lambda *ps: core and col.event_status(col.event_parties("<div>" + "".join(party(*p) for p in ps)), own)  # noqa: E731
    assert status(("ACME CORP", "Subject", 12345), ("BERKSHIRE", "Filed by", 1067983)) == ("VERIFIED", "ACME CORP")
    assert status(("BERKSHIRE", "Subject", 1067983), ("BUFFETT", "Filed by", 315090)) == ("ABOUT_SELF", "BERKSHIRE")
    assert status(("ACME CORP", "Subject", 12345), ("SOMEONE", "Filed by", 777))[0] == "PENDING"      # 申报人不是这家机构
    assert status(("ACME CORP", "Subject", 12345))[0] == "PENDING" and status()[0] == "PENDING"


@pytest.fixture
def sec(monkeypatch):
    """假 SEC：dirs = {cik: 目录}，pages = {网址结尾: 内容或异常}。"""
    env = {"dirs": {}, "html": {}}
    ciks = [e["cik"] for i in core.INSTITUTIONS.values() for e in i["entities"]] + [1079114]

    def recent(cik):
        d = env["dirs"].get(cik, [])
        if isinstance(d, Exception):
            raise d
        return d

    def get(url):
        x = env["html"].get(url.rsplit("/", 1)[-1], requests.Timeout())
        if isinstance(x, Exception):
            raise x
        return Resp(text=x)
    monkeypatch.setattr(col, "recent", recent)
    monkeypatch.setattr(sm, "_get", get)
    env["ciks"] = ciks
    return env


def meta(form, acc, period="", filed="2026-12-01"):
    return {"form": form, "accession": acc, "filed": filed, "period": period, "accepted": filed + "T21:00:00.000Z", "doc": ""}


def test_event_stays_pending_until_identity_confirmed(sec, tmp_path):
    sec["dirs"][1067983] = [meta("SCHEDULE 13G/A", "a-1"), meta("SC 13D", "a-2")]
    _, ev, issues = col.collect_sec(tmp_path, [Q3, Q2])
    assert {e["status"] for e in ev} == {"PENDING"} and issues == []
    sec["html"] = {"a-1-index.htm": party("ACME", "Subject", 5) + party("BRK", "Filed by", 1067983), "a-2-index.htm": party("BRK", "Subject", 1067983) + party("X", "Filed by", 9)}
    _, ev, _ = col.collect_sec(tmp_path, [Q3, Q2])
    assert {e["accession"]: e["status"] for e in ev} == {"a-1": "VERIFIED", "a-2": "ABOUT_SELF"}


def test_issues_are_structured_by_institution_and_quarter(sec, tmp_path, monkeypatch):
    sec["dirs"] = {1536411: requests.Timeout(), 1079114: requests.Timeout(), 1656456: [meta("13F-HR", "b-1", Q3)]}
    monkeypatch.setattr(col, "fetch_filing", lambda cik, m: (_ for _ in ()).throw(ValueError("持仓行 CUSIP 缺失或非法")))
    fs, _, issues = col.collect_sec(tmp_path, [Q3, Q2])
    assert [(i["inst"], i["stage"], i["period"]) for i in issues] == [("duquesne", "DIRECTORY", None), ("appaloosa", "FILING", Q3), ("greenlight", "RELATED", None)]
    assert fs[0]["error"] and not (tmp_path / "filings").exists()


def test_psh_page_and_fact_sheet_gate():
    html = '<td>Dec 14, 2026</td><td>x</td><a href="https://assets.pershingsquareholdings.com/wp-content/uploads/2026/12/1/PSH-Fact-Sheet-November-2026-Website.pdf">PDF</a>'
    d = col.parse_psh_page(html)
    assert (d[0]["date"], d[0]["kind"]) == ("2026-12-14", "月报")
    names = ["Alcon Inc.", "Netflix, Inc.", "Uber Technologies, Inc.", "Visa Inc.", "Microsoft Corporation"]
    # 真实版式：标题全大写带脚注号，公司名和行业各占一行
    text = "PORTFOLIO COMPANY HOLDINGS (7)\n" + "\n".join(f"{n}\nFinancials" for n in names) + "\nBOARD OF DIRECTORS\nJane Doe\n"
    assert col.parse_fact_sheet(text, {core._norm(x) for x in ("ALCON AG", "NETFLIX INC.", "UBER TECHNOLOGIES INC", "VISA INC", "MICROSOFT CORP")}) == names
    assert col.parse_fact_sheet(text, {"SOMETHINGELSE"}) == []


def test_psh_sheet_failed_retries_unparsed_daily_ok_stops(tmp_path, monkeypatch):
    pypdf = pytest.importorskip("pypdf")
    url = "https://assets.pershingsquareholdings.com/PSH-Fact-Sheet-November-2026.pdf"
    calls, mode = [], {"v": "fail", "names": []}

    def get(u, **k):
        if u != url:
            return Resp(text=f'Dec 14, 2026 <a href="{url}">')
        calls.append(u)
        return Resp(500 if mode["v"] == "fail" else 200, content=b"x")
    monkeypatch.setattr(requests, "get", get)
    monkeypatch.setattr(pypdf, "PdfReader", lambda b: type("P", (), {"pages": []})())
    monkeypatch.setattr(col, "parse_fact_sheet", lambda t, k: mode["names"])
    go = lambda day: col.collect_psh(tmp_path, set(), day)  # noqa: E731
    out, issues = go("d1")
    assert out["sheets"][url]["status"] == "FAILED" and issues[0]["stage"] == "PSH" and issues[0]["inst"] is None
    mode["v"] = "ok"
    out, issues = go("d1")
    assert out["sheets"][url]["status"] == "UNPARSED" and issues == [] and len(calls) == 2
    go("d1")
    assert len(calls) == 2
    mode["names"] = ["A"]
    assert go("d2")[0]["sheets"][url]["status"] == "OK"
    go("d3")
    assert len(calls) == 3


# ---------------------------------------------------------------- 整条流程

@pytest.fixture
def flow(tmp_path, monkeypatch):
    """假采集层：filings / issues / events / docs 可在测试里改。"""
    env = {"filings": [filing(Q2, BASE), filing(Q3, BASE)], "issues": [], "events": [], "docs": [], "sent": []}
    monkeypatch.setattr(watch.col, "collect_sec", lambda data, q: (json.loads(json.dumps(env["filings"])), env["events"], list(env["issues"])))
    monkeypatch.setattr(watch.col, "collect_prices", lambda data, f: ({p: {c: ["", x, ""] for c, x in PX.items()} for p in (Q2, Q3)}, []))
    monkeypatch.setattr(watch.col, "collect_psh", lambda data, known, today: ({"docs": env["docs"], "sheets": {}}, []))
    monkeypatch.setattr(watch, "send_discord", lambda text, dry_run=True: env["sent"].append((dry_run, text)) or env.get("ok", True))
    env["run"] = lambda **k: watch.run(tmp_path, today=date(2026, 12, 31), **k)
    p, q = tmp_path / "docs/institutional_holdings.json", tmp_path / "data/institutional_13f/state.json"
    env["page"], env["state"] = (lambda: json.loads(p.read_text())), (lambda: json.loads(q.read_text()))
    env["bytes"] = lambda: (p.read_bytes(), q.read_bytes())
    env["card"] = lambda k: next(i for i in env["page"]()["institutions"] if i["key"] == k)
    return env


def restated(extra, acc="r"):
    return filing(Q3, BASE + extra, acc=acc, form="13F-HR/A", amendment="RESTATEMENT", filed="2026-12-01")


TIMEOUT = col.issue("DIRECTORY", "SEC 目录没读到（Timeout）", "duquesne", cik=1536411)


def test_baseline_silent_then_one_alert_then_dedup_after_restart(flow):
    assert flow["run"](send=True) == 0 and flow["sent"] == []
    before = flow["bytes"]()
    assert flow["run"](send=True) == 0 and flow["bytes"]() == before          # 无变化：文件一个字节都不改
    flow["filings"].append(restated([row("DDD000004", 9)]))
    flow["run"](send=True)
    assert len(flow["sent"]) == 1 and "新建仓：0 → 9 股" in flow["sent"][0][1]
    flow["run"](send=True)
    assert len(flow["sent"]) == 1


def test_dry_run_is_not_delivery_and_resume_sends_once(flow):
    """复核复现：预览后开启发送，实际请求为 0。"""
    flow["run"]()
    flow["filings"].append(restated([row("DDD000004", 9)]))
    flow["run"]()
    flow["run"]()
    assert [dry for dry, _ in flow["sent"]] == [True] and flow["state"]()["sent"] == {} and len(flow["state"]()["previewed"]) == 1
    flow["run"](send=True)
    flow["run"](send=True)
    assert [dry for dry, _ in flow["sent"]] == [True, False] and "暂停期间" in flow["sent"][1][1]
    assert list(flow["state"]()["sent"].values()) == ["listed"] and flow["state"]()["previewed"] == {}


def test_failed_send_is_retried(flow):
    flow["run"]()
    flow["filings"].append(restated([row("DDD000004", 9)]))
    flow["ok"] = False
    flow["run"](send=True)
    assert flow["state"]()["sent"] == {}
    flow["ok"] = True
    flow["run"](send=True)
    flow["run"](send=True)
    assert len(flow["sent"]) == 2


def test_directory_failure_marks_stale_and_blocks_alert_and_consensus(flow):
    """复核复现：目录 Timeout 时 run 返回 1 而 stale=false。"""
    two = {"inst": "appaloosa", "cik": 1656456}
    add = [row("DDD000004", 9)]
    flow["filings"] = [filing(Q2, BASE), filing(Q3, BASE + add), filing(Q2, BASE, **two), filing(Q3, BASE + add, **two)]
    flow["run"](send=True)
    good = flow["page"]()
    assert len(good["consensus"][Q3]) == 1 and flow["card"]("duquesne")["stale"] is False
    flow["issues"] = [TIMEOUT]
    flow["filings"].append(restated([*add, row("EEE000005", 5)]))
    assert flow["run"](send=True) == 1
    now, card = flow["page"](), flow["card"]("duquesne")
    assert now["rows"] == good["rows"] and card["stale"] and card["blocked"] == [Q3] and card["issues"] == [TIMEOUT["message"]]
    assert now["consensus"][Q3] == [] and flow["sent"] == [] and flow["card"]("appaloosa")["stale"] is False
    flow["issues"] = []
    assert flow["run"](send=True) == 0
    assert flow["card"]("duquesne")["stale"] is False and len(flow["sent"]) == 1 and "Eee Inc 新建仓" in flow["sent"][0][1]


def test_first_run_without_data_is_unavailable_and_baselined_later(flow):
    keep, flow["filings"], flow["issues"] = flow["filings"], [], [TIMEOUT]
    flow["run"](send=True)
    assert flow["card"]("duquesne")["latest"] is None and flow["card"]("duquesne")["stale"] is True
    flow["filings"], flow["issues"] = keep[:1] + [filing(Q3, BASE + [row("DDD000004", 9)])], []
    flow["run"](send=True)
    assert flow["sent"] == [] and "duquesne" in flow["state"]()["insts"]


def test_filing_failure_keeps_last_valid_page_and_reports_once(flow):
    flow["run"]()
    good = flow["page"]()
    flow["filings"].append(filing(Q2, [], acc="x", form="13F-HR/A", filed="2026-12-02", error=True))
    flow["issues"] = [col.issue("FILING", "没解析成功", "duquesne", Q2, 1536411, "x")]
    assert flow["run"](send=True) == 1
    assert flow["page"]()["rows"] == good["rows"] and flow["card"]("duquesne")["blocked"] == [Q2, Q3]
    for _ in range(10):
        flow["run"](send=True)
    assert sum("连续失败" in t for _, t in flow["sent"]) == 1


def test_psh_refusal_is_shown_but_not_a_failed_run(flow, monkeypatch):
    monkeypatch.setattr(watch.col, "collect_psh", lambda *a: ({"docs": [], "sheets": {}}, [col.issue("PSH", "PSH 官方资料页没读到（HTTPError）")]))
    for _ in range(8):
        assert flow["run"](send=True) == 0
    assert flow["sent"] == [] and flow["state"]()["failures"] == 0 and flow["page"]()["issues"][0]["stage"] == "PSH"


def test_only_verified_events_alert(flow):
    ev = {"inst": "duquesne", "cik": 1536411, "form": "SC 13G", "filed": "2026-12-05", "accepted": "", "issuer": "ACME", "url": "https://u"}
    flow["run"](send=True)
    flow["events"] = [{**ev, "accession": "p", "status": "PENDING", "issuer": ""}, {**ev, "accession": "s", "status": "ABOUT_SELF"}]
    flow["run"](send=True)
    assert flow["sent"] == [] and [e["accession"] for e in flow["page"]()["events"]] == ["p"]
    flow["events"][0].update(status="VERIFIED", issuer="ACME")
    flow["run"](send=True)
    assert len(flow["sent"]) == 1 and "不等于买卖" in flow["sent"][0][1]


def test_summary_counts_rest_and_page_has_every_item(flow):
    flow["run"](send=True)
    flow["filings"].append(restated([row(f"Z{i:08d}", 100 + i) for i in range(80)]))
    flow["docs"] = []
    flow["run"](send=True)
    text, sent = flow["sent"][0][1], flow["state"]()["sent"]
    listed = sum(v == "listed" for v in sent.values())
    assert len(text) <= 1900 and len(sent) == 80 and 0 < listed < 80 and f"另有 {80 - listed} 条没有逐条列出" in text
    page = flow["page"]()
    assert {i.split("|")[3] for i in sent} == {r[5] for r in page["rows"] if r[1] == Q3 and r[7] == "NEW"}


def test_official_docs_say_how_many_left(flow):
    doc = lambda i: {"url": f"https://d/{i}", "title": f"T{i}", "date": "", "kind": "其他公告"}  # noqa: E731
    flow["docs"] = [doc(0)]
    flow["run"](send=True)
    flow["docs"] = [doc(i) for i in range(9)]
    flow["run"](send=True)
    assert flow["sent"][0][1].count("https://d/") == 5 and "另有 3 条" in flow["sent"][0][1]


def test_atomic_write_keeps_old_file(tmp_path):
    p = tmp_path / "a.json"
    col.write_json(p, {"a": 1})
    with pytest.raises(TypeError):
        col.write_json(p, {"a": object()})
    assert json.loads(p.read_text()) == {"a": 1} and list(tmp_path.iterdir()) == [p]


@pytest.fixture
def fund(monkeypatch):
    import pandas as pd
    env = {"asked": [], "px": PX, "fs": {}}

    def rec():
        return pd.DataFrame([{"form": "13F-HR", "reportDate": f["period"], "accessionNumber": a, "filingDate": f["filed"], "acceptanceDateTime": ""} for a, f in env["fs"].items()])
    monkeypatch.setattr(sm, "submissions", lambda cik: (env["asked"].append(cik) or "X", rec()))
    monkeypatch.setattr(col, "fetch_filing", lambda cik, m: {**env["fs"][m["accession"]], "cik": cik})
    monkeypatch.setattr(col, "ftd_blob", lambda p: (_ for _ in ()).throw(requests.Timeout()))
    monkeypatch.setattr(col, "read_json", lambda p, d: d)
    monkeypatch.setattr(col, "focus_prices", lambda root, ps: {p: {c: ["", x, ""] for c, x in env["px"].items()} for p in ps})
    return env


def test_fund_changes_normalises_units_and_counts_everything(fund):
    fs = {"q2": filing(Q2, BASE), "q3": filing(Q3, BASE + [row(f"Z{i:08d}", 100) for i in range(9)] + [row("SPL000005", 5, put_call="Call")])}
    fund["fs"] = {k: {**f, "rows": [{**r, "value": r["value"] / 1000} for r in f["rows"]]} for k, f in fs.items()}
    c = sm.fund_changes(1336528)
    assert fund["asked"] == [2026053] and c["总市值"] == pytest.approx(170_000 + 9 * 1000) and c["只数"]["新建仓"] == 9
    assert len(c["新建仓"]) == 6 and len(c["全部"]["新建仓"]) == 9


def test_fund_changes_without_reference_prices_gives_no_amounts(fund):
    fund["fs"], fund["px"] = {"q2": filing(Q2, BASE), "q3": filing(Q3, BASE[:2])}, {}
    c = sm.fund_changes(1)
    assert "单位没核实" in c["错误"] and not {"总市值", "前五大", "全部"} & set(c)


def _fund(quarter, **acts):
    import pandas as pd
    cols = ["nameOfIssuer", "title", "cusip", "kind"]
    return {"季度": quarter, "全部": {k: pd.DataFrame(acts.get(k, []), columns=cols) for k in ("新建仓", "加仓", "减仓", "清仓")}}


def test_old_report_consensus_same_quarter_unique_fund_and_share_class():
    from scripts import smart_money
    a, c = ("ALPHABET INC", "CL A", "A1", "STOCK"), ("ALPHABET INC", "CL C", "C1", "STOCK")
    q, rows, skipped = smart_money.consensus([("甲", _fund(Q3, 加仓=[a, a, c])), ("乙", _fund(Q3, 减仓=[a])), ("丙", _fund(Q2, 加仓=[a]))])
    got = {v["名称"]: (v["买"], v["卖"]) for v in rows}
    assert q == Q3 and skipped == [f"丙（{Q2}）"]
    assert got == {"Alphabet Inc（CL A） ⚖️分歧": (["甲"], ["乙"]), "Alphabet Inc（CL C）": (["甲"], [])}
