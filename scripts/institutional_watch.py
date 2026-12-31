"""六大机构持仓：增量检查 SEC 新申报 → 重建 docs/institutional_holdings.json → 有新披露时出一条中文提醒。

python scripts/institutional_watch.py            # 采集并更新文件；提醒只打印（默认）
python scripts/institutional_watch.py --send     # 提醒真发到 DISCORD_WEBHOOK_URL（须用户开通）
python scripts/institutional_watch.py --offline  # 不联网，只用缓存重建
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


def _num(v, digits=0):
    return None if v is None else round(v, digits) if digits else int(round(v))


def payload(built: dict, events: list[dict], psh: dict, tickers: dict, broken: set[str], old: dict | None = None) -> dict:
    """网页用的 JSON。某家有新申报但没解析成功时，整家沿用上次发布的内容并标 stale，不用半份数据覆盖。"""
    old = old or {}
    snaps, by = built["snapshots"], {}
    for c in built["changes"]:
        by.setdefault((c["inst"], c["period"]), []).append(c)
    insts, rows, filings = [], [], []
    for key, inst in core.INSTITUTIONS.items():
        previous = next((x for x in old.get("institutions", []) if x["key"] == key), None)
        if key in broken and previous and previous.get("latest"):
            insts.append({**previous, "stale": True})
            rows += [r for r in old["rows"] if r[0] == key]
            filings += [f for f in old["filings"] if f["inst"] == key]
            continue
        periods = sorted(p for k, p in snaps if k == key)
        for p in periods:
            s = snaps[(key, p)]
            total = sum(h["value"] for h in s["holdings"].values()) if s["unit"]["scale"] else None
            changes = by.get((key, p), [])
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
                                      "url": f"https://www.sec.gov/Archives/edgar/data/{cik}/{f['accession'].replace('-', '')}/{f['accession']}-index.htm"} for f in s["used"]]})
        insts.append({"key": key, "name": inst["name"], "zh": inst["zh"], "latest": periods[-1] if periods else None, "stale": key in broken})
    quarters = sorted({f["period"] for f in filings}, reverse=True)
    shared = {q: core.consensus([dict(zip(FIELDS, r)) for r in rows if r[1] == q and r[7] != "BASE"], q) for q in quarters}
    sheets = [{"date": d["date"], "title": d["title"], "url": d["url"], "names": psh["sheets"].get(d["url"], [])}
              for d in psh.get("docs", []) if d["url"] in psh.get("sheets", {})]
    return {"schema": 1, "weight": 0.0, "fields": FIELDS, "institutions": insts, "filings": filings, "rows": rows, "consensus": shared,
            "events": [e for e in events if not e.get("about_self")][:60], "psh": {"docs": psh.get("docs", [])[:24], "sheets": sheets}}


def psh_alert(new: list[dict]) -> str:
    return "".join(f"\n- 📄 PSH 官方{d['kind']}：{d['title']}{'（' + d['date'] + '）' if d['date'] else ''} <{d['url']}>" for d in new[:5])


def run(root: Path = ROOT, offline: bool = False, send: bool = False, today: date | None = None) -> int:
    data, page_json = root / "data" / "institutional_13f", root / "docs" / "institutional_holdings.json"
    state = col.read_json(data / "state.json", {})
    before = dict(state)
    quarters = core.quarter_ends(QUARTERS, today or date.today())
    if offline:
        filings = [col.read_json(p, {}) for p in sorted((data / "filings").glob("*.json"))]
        events, errors = col.read_json(data / "events.json", []), []
        prices, psh = col.read_json(data / "prices.json", {}), col.read_json(data / "psh.json", {"docs": [], "sheets": {}})
    else:
        filings, events, errors = col.collect_sec(data, quarters)
        prices, more = col.collect_prices(data, filings)
        known = {core._norm(r["issuer"]) for f in filings if f.get("inst") == "pershing" for r in f.get("rows") or []}
        psh, more2 = col.collect_psh(data, known)
        errors += more + more2
    for e in errors:
        print("[失败]", e)
    if not any(f.get("rows") for f in filings):
        print("没有任何可用申报，保留上次发布的文件")
    else:
        filings = [f for f in filings if f["period"] in quarters]
        need = {}
        for f in filings:
            need.setdefault(f["period"], set()).update(r["cusip"] for r in f["rows"])
        ref = col.focus_prices(root, need)
        for p, v in prices.items():
            ref.setdefault(p, {}).update({c: x for c, x in v.items() if x and x[1]})
        tickers = col.ticker_map(ref)
        built = core.build(filings, {p: {c: x[1] for c, x in v.items()} for p, v in ref.items()}, col.adjusted_prices(root, tickers, need), tickers)
        broken = {f["inst"] for f in filings if f.get("error")}
        old = col.read_json(page_json, {})
        new = payload(built, events, psh, tickers, broken, old)
        if {k: v for k, v in old.items() if k != "generated"} != new:
            col.write_json(page_json, {**new, "generated": col.now_iso()})
            print("已更新", page_json.name)
        else:
            print("没有变化")
        usable = [c for c in built["changes"] if c["inst"] not in broken]
        changes, fresh_events, nxt = core.pending_alerts(usable, [e for e in events if not e.get("about_self")], built["latest"], state)
        docs = {d["url"]: d["date"] for d in psh.get("docs", [])}
        new_docs = [d for d in psh.get("docs", []) if d["url"] not in state.get("psh", {})] if state.get("psh") else []
        nxt["psh"] = {**state.get("psh", {}), **docs}
        text = core.alert_text(changes, fresh_events, PAGE, 1900 - len(psh_alert(new_docs)))
        if new_docs:
            text = (text or "**机构官方资料更新**") + psh_alert(new_docs)
        ok = True
        if text:
            print(f"[提醒] {len(changes)} 条变动、{len(fresh_events)} 条 13D/G、{len(new_docs)} 份官方资料；{'发送' if send else '只打印，未发送'}")
            ok = send_discord(text, dry_run=not send)
        elif not state.get("baseline"):
            print("首次运行：只建立基线，不补发旧报告")
        if ok:
            state = {**nxt, "failures": state.get("failures", 0), "notified": state.get("notified", False)}
    if errors and not offline:
        state["failures"] = min(state.get("failures", 0) + 1, FAILS_BEFORE_NOTICE)
        if state["failures"] >= FAILS_BEFORE_NOTICE and not state.get("notified"):
            state["notified"] = send_discord("⚠️ 机构持仓采集连续失败，网页保留上次有效数据：" + "；".join(errors[:4]), dry_run=not send)
    elif not offline:
        state.update(failures=0, notified=False, last_ok=(today or date.today()).isoformat())   # 只记到天：没有新披露时一天最多一次提交
    if state != before:
        col.write_json(data / "state.json", state)
    return 1 if errors and not offline else 0


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--send", action="store_true")
    ap.add_argument("--offline", action="store_true")
    a = ap.parse_args()
    raise SystemExit(run(offline=a.offline, send=a.send))
