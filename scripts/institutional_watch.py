"""六大机构持仓：增量检查 SEC 新申报 → 重建 docs/institutional_holdings.json → 有新披露时出一条中文提醒。

python scripts/institutional_watch.py                         # 采集 + 提醒预览（只打印）
python scripts/institutional_watch.py --stage collect         # 只采集、更新网页数据
python scripts/institutional_watch.py --stage alert --send    # 只按已发布的网页数据发提醒（须用户开通）
python scripts/institutional_watch.py --offline               # 不联网，只用缓存重建

提醒的三种记录分开存（data/institutional_13f/state.json）：
  baseline   首次看到某家机构时已有的披露，不补发
  previewed  提醒关闭期间只打印过的，不算送达
  sent       Discord 确认收下的；值为 listed（逐条列出）或 summary（只计入汇总条数，明细在看板）
重新开通时：每家机构最新一季里没有送达过的，合并成一条补报；更早季度的不补。
没有变化就不改文件、不发消息。观察，0 票，不构成投资建议。"""
from __future__ import annotations

import argparse
import sys
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from quant_lab import institutional_13f as core  # noqa: E402
from quant_lab import institutional_collect as col  # noqa: E402
from quant_lab.notify import send_discord  # noqa: E402

PAGE = "https://uscrecycling-bit.github.io/git/holdings.html"
QUARTERS = 9                                     # 8 个季度的变动需要 9 份快照
FAILS_BEFORE_NOTICE = 6                          # 连续失败这么多次才报一次（每小时一次，约 6 小时）
FIELDS = ["inst", "period", "ticker", "issuer", "title", "cusip", "kind", "action", "shares_prev", "shares", "chg_pct", "value_prev", "value",
          "weight", "major", "accession", "note"]
ALERTS = ("NEW", "ADD", "CUT", "EXIT")


def _num(v, digits=0):
    return None if v is None else round(v, digits) if digits else int(round(v))


def _index_url(cik, accession: str) -> str:
    return f"https://www.sec.gov/Archives/edgar/data/{cik}/{accession.replace('-', '')}/{accession}-index.htm"


def payload(built: dict, events: list[dict], psh: dict, tickers: dict, issues: list[dict], old: dict | None = None) -> dict:
    """网页用的 JSON。某家机构的目录、关联主体或申报没读成功 = 当前状态未确认：沿用上次发布的内容并标 stale，
    从受影响的季度起不参与共同操作统计；从来没有数据的标不可用。"""
    old, snaps, by = old or {}, built["snapshots"], {}
    for c in built["changes"]:
        by.setdefault((c["inst"], c["period"]), []).append(c)
    insts, rows, filings, blocked = [], [], [], set()
    for key, inst in core.INSTITUTIONS.items():
        mine = [i for i in issues if i["inst"] == key]
        card = {"key": key, "name": inst["name"], "zh": inst["zh"], "stale": bool(mine), "issues": [i["message"] for i in mine]}
        previous = next((x for x in old.get("institutions", []) if x["key"] == key and x.get("latest")), None)
        if mine and previous:
            card["latest"] = previous["latest"]
            rows += [r for r in old["rows"] if r[0] == key]
            filings += [f for f in old["filings"] if f["inst"] == key]
        else:
            periods = sorted(p for k, p in snaps if k == key)
            card["latest"] = periods[-1] if periods else None
            for p in periods:
                _add_quarter(key, inst, p, snaps[(key, p)], by.get((key, p), []), tickers, rows, filings)
        if mine:
            start = min([i["period"] for i in mine if i["period"]] + [card["latest"] or "9999"])
            blocked |= {(key, f["period"]) for f in filings if f["inst"] == key and f["period"] >= start}
        card["blocked"] = sorted(p for k, p in blocked if k == key)
        insts.append(card)
    changes = [dict(zip(FIELDS, r)) for r in rows]
    quarters = sorted({f["period"] for f in filings}, reverse=True)
    return {"schema": 2, "weight": 0.0, "fields": FIELDS, "institutions": insts, "filings": filings, "rows": rows,
            "consensus": {q: core.consensus(changes, q, blocked) for q in quarters},
            "events": [e for e in events if e["status"] != "ABOUT_SELF"], "psh": psh, "issues": issues}


def _add_quarter(key, inst, p, s, changes, tickers, rows, filings) -> None:
    total = sum(h["value"] for h in s["holdings"].values()) if s["unit"]["scale"] else None
    items = changes or [{"key": k, **h, "action": "BASE", "shares_prev": None, "value_prev": None, "chg_pct": None, "major": False, "note": "",
                         "ticker": tickers.get(h["cusip"], ""), "accession": s["last"]["accession"]} for k, h in s["holdings"].items()]
    for c in items:
        w = c["value"] / total * 100 if total and c["value"] is not None else None
        rows.append([key, p, c["ticker"], c["issuer"], c["title"], c["cusip"], c["kind"], c["action"], _num(c["shares_prev"]), _num(c["shares"]),
                     _num(c["chg_pct"], 2), _num(c["value_prev"]), _num(c["value"]), _num(w, 3), int(bool(c["major"])), c["accession"], c["note"]])
    cik = s["entity"]["cik"]
    filings.append({"inst": key, "period": p, "filed": s["first_filed"], "accepted": s["last"].get("accepted") or "", "total": _num(total),
                    "n": len(s["holdings"]), "counts": core.counts(changes, False), "options": core.counts(changes, True), "compare": s["compare"],
                    "unit": s["unit"]["unit"], "unit_samples": s["unit"]["samples"], "complete": s["complete"], "notes": s["notes"],
                    "entity": s["entity"].get("label") or inst["name"], "cik": cik,
                    "docs": [{"form": f["form"], "amendment": f.get("amendment") or "", "accession": f["accession"], "filed": f["filed"],
                              "rows": len(f["rows"]), "url": _index_url(cik, f["accession"])} for f in s["used"]]})


def core_issues(issues: list[dict]) -> list[dict]:
    """PSH 官网是补充来源，会拒绝自动访问：只在网页写明，不把整个任务标红，也不算 SEC 采集失败。"""
    return [i for i in issues if i["stage"] != "PSH"]


def collect(root: Path, offline: bool, today: date) -> int:
    data, page = root / "data" / "institutional_13f", root / "docs" / "institutional_holdings.json"
    quarters = core.quarter_ends(QUARTERS, today)
    if offline:
        filings = [col.read_json(p, {}) for p in sorted((data / "filings").glob("*.json"))]
        events, issues = col.read_json(data / "events.json", []), []
        prices, psh = col.read_json(data / "prices.json", {}), col.read_json(data / "psh.json", {"docs": [], "sheets": {}})
    else:
        filings, events, issues = col.collect_sec(data, quarters)
        prices, more = col.collect_prices(data, filings)
        known = {core._norm(r["issuer"]) for f in filings if f.get("inst") == "pershing" for r in f.get("rows") or []}
        psh, more2 = col.collect_psh(data, known, today.isoformat())
        issues = issues + more + more2
    for i in issues:
        print("[失败]", core.INSTITUTIONS[i["inst"]]["name"] if i["inst"] else i["stage"], i["accession"] or i["period"] or "", i["message"])
    filings = [f for f in filings if f["period"] in quarters]
    ref, adjusted, tickers = col.references(root, filings, prices)
    old = col.read_json(page, {})
    new = payload(core.build(filings, ref, adjusted, tickers), events, psh, tickers, issues, old)
    if {k: v for k, v in old.items() if k != "generated"} != new:
        col.write_json(page, {**new, "generated": col.now_iso()})
        print("已更新", page.name)
    else:
        print("没有变化")
    return 1 if core_issues(issues) else 0


def _candidates(d: dict) -> tuple[list[dict], list[dict], list[dict]]:
    """从已发布的网页数据取提醒候选，所以看板一定包含每一条。未确认（stale）的机构整家不出提醒。"""
    ok = {i["key"]: i["latest"] for i in d["institutions"] if i["latest"] and not i["stale"]}
    info = {(f["inst"], f["period"]): f for f in d["filings"]}
    changes = []
    for r in d["rows"]:
        c = dict(zip(d["fields"], r))
        if ok.get(c["inst"]) != c["period"] or c["action"] not in ALERTS:
            continue
        f = info[(c["inst"], c["period"])]
        doc = next((x for x in f["docs"] if x["accession"] == c["accession"]), f["docs"][-1])
        c["key"] = f"{c['cusip']}|{c['kind'] if c['kind'] in (*core.OPTIONS, 'NOTE') else 'EQ'}"
        changes.append({**c, "id": "c|" + core.alert_id(c), "filed": doc["filed"], "url": doc["url"]})
    events = [{**e, "id": "e|" + e["accession"]} for e in d["events"] if e["inst"] in ok]
    return changes, events, [{**x, "id": "d|" + x["url"]} for x in d["psh"].get("docs", [])]


def alert(root: Path, send: bool, today: date, count_failure: bool = True) -> int:
    path = root / "data" / "institutional_13f" / "state.json"
    before, d = col.read_json(path, {}), col.read_json(root / "docs" / "institutional_holdings.json", {})
    if d.get("schema") != 2:
        print("还没有网页数据，不提醒")
        return 0
    state = {"insts": [], "baseline": {}, "previewed": {}, "sent": {}, "failures": 0, "notified": False, "failure_previewed": False, **before}
    state = {k: dict(v) if isinstance(v, dict) else list(v) if isinstance(v, list) else v for k, v in state.items()}
    changes, events, docs = _candidates(d)
    # 每家机构各自建基线：首次运行时没读到的机构，等它第一次确认后再建，不会把旧报告当新披露
    compare = {(f["inst"], f["period"]): f["compare"] for f in d["filings"]}
    ready = [i["key"] for i in d["institutions"] if i["latest"] and not i["stale"] and compare[(i["key"], i["latest"])] not in ("UNIT_UNVERIFIED", "INCOMPLETE")]
    for key in [k for k in ready if k not in state["insts"]]:
        state["insts"].append(key)
        state["baseline"].update({x["id"]: x["accession"] for x in changes + events if x["inst"] == key})
        print(f"{key}：首次确认，建立基线，不补发旧报告")
    if docs and "psh_docs" not in state["insts"]:
        state["insts"].append("psh_docs")
        state["baseline"].update({x["id"]: x["date"] for x in docs})
    changes = [c for c in changes if c["inst"] in state["insts"]]
    events = [e for e in events if e["inst"] in state["insts"] and e["status"] == "VERIFIED"]          # 待核身份的不提醒
    todo = set(core.undelivered({x["id"]: "" for x in changes + events + docs}, state))
    if not send:
        todo -= set(state["previewed"])
    pick = [[x for x in xs if x["id"] in todo] for xs in (changes, events, docs)]
    text, shown = core.alert_text(*pick, PAGE, resumed=send and bool(todo & set(state["previewed"])))
    if text:
        print(f"[提醒] 变动 {len(pick[0])}、13D/G {len(pick[1])}、官方资料 {len(pick[2])}；逐条列出 {len(shown)}；{'发送' if send else '只打印，不算送达'}")
        done = send_discord(text, dry_run=not send)
        if send and done:
            state["sent"].update({i: "listed" if i in shown else "summary" for i in todo})
            state["previewed"] = {k: v for k, v in state["previewed"].items() if k not in todo}
        elif not send:
            state["previewed"].update({i: today.isoformat() for i in todo})
    failed = core_issues(d["issues"])
    if failed and count_failure:
        state["failures"] = min(state["failures"] + 1, FAILS_BEFORE_NOTICE)
        flag = "notified" if send else "failure_previewed"
        if state["failures"] >= FAILS_BEFORE_NOTICE and not state[flag]:
            state[flag] = send_discord("⚠️ 机构持仓采集连续失败，网页保留上次有效数据：" + "；".join(i["message"] for i in failed[:4]), dry_run=not send)
    elif not failed:
        state.update(failures=0, notified=False, failure_previewed=False, last_ok=today.isoformat())     # 只记到天：没有新披露时一天最多一次提交
    if state != before:
        col.write_json(path, state)
    return 0


def run(root: Path = ROOT, offline: bool = False, send: bool = False, today: date | None = None, stage: str = "all") -> int:
    today, code = today or date.today(), 0
    if stage in ("all", "collect"):
        code = collect(root, offline, today)
    if stage in ("all", "alert"):
        alert(root, send, today, count_failure=not offline)
    return code


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["all", "collect", "alert"], default="all")
    ap.add_argument("--send", action="store_true")
    ap.add_argument("--offline", action="store_true")
    a = ap.parse_args()
    raise SystemExit(run(offline=a.offline, send=a.send, stage=a.stage))
