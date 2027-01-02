"""看盘暗池：四类前端标签、五级证据、独立属性；? 不隐藏；合计不重复记账。"""
from __future__ import annotations

import json
import sys
import threading
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]

import live_window as lw  # noqa: E402
from quant_lab.dpim_resolve import attach_dpim  # noqa: E402

HTML = (ROOT / "scripts" / "live_window_new.html").read_text(encoding="utf-8")


def test_html_four_front_labels_and_no_hidden_prints():
    assert "function darkDir(" in HTML
    assert "BUY" in HTML and "SELL" in HTML and "MID" in HTML
    assert "主买倾向" in HTML and "主卖倾向" in HTML and "中间价成交" in HTML and "方向未知" in HTML
    assert "darkDir(r)!=='?'" not in HTML
    assert "filter(r=>darkDir" not in HTML
    assert "共 ${l.length} 笔" in HTML
    assert "r.dpim" in HTML
    assert "tick↑" in HTML
    assert "AFTER HOURS" in HTML or "attributes" in HTML
    assert "tg.MID" in HTML and "tr.MID" in HTML and "tr.UNK" in HTML
    assert ".tg.BUY" in HTML and "#22b573" in HTML
    assert ".tg.SELL" in HTML and "#f0544f" in HTML
    assert ".tg.MID" in HTML and "#6b7280" in HTML
    assert ".tg.unkq" in HTML and "dashed" in HTML
    assert "tag.title=darkTip(r)" in HTML
    assert "特殊条件" in HTML and "盘前盘后" in HTML and "报价过时" in HTML and "价差外" in HTML
    old = (ROOT / "scripts" / "live_window.html").read_text(encoding="utf-8")
    assert "d-mid" in old and "d-unk" in old and "darkDir(r)!=='unk'" not in old
    assert "#dlist .sb.buy{color:#052e16;background:var(--bull)}" in old
    assert "#dlist .sb.sell{color:#450a0a;background:var(--bear)}" in old
    assert "#dlist .sb.mid{color:#f3f4f6;background:#6b7280}" in old
    assert "#dlist .sb.unk{color:#fafafa;background:#3f3f46;border:1px dashed #d4d4d8}" in old
    assert "badge.title=" in old
    assert "特殊条件" in old and "盘前盘后" in old and "报价过时" in old and "价差外" in old
    assert "BULL/BEAR/MID/?" in HTML
    assert "严格净额只计 A" not in HTML
    assert "A买" not in HTML and "A卖" not in HTML
    assert "bits.push(d.grade)" not in HTML
    assert "净额 = BULL − BEAR" in HTML
    assert "d.grade" not in HTML.split("function darkShare")[1].split("function pageDark")[0]
    assert "d.grade" not in HTML.split("function darkTip")[1].split("function darkWhy")[0]
    assert "d.grade" not in HTML.split("function darkSideCell")[1].split("function darkShare")[0]


def test_attach_dpim_does_not_change_existing_side_fields():
    row = {"price": 100.10, "bid": 100.00, "ask": 100.10, "ns": 1_767_000_000_500_000_000,
           "quote_ts": 1_767_000_000_200_000_000, "conditions": ["@"], "when": "",
           "side": "bull", "dark": {"dir": "buy", "badge": "BUY"}}
    attach_dpim(row)
    assert row["side"] == "bull" and row["dark"]["dir"] == "buy"
    assert row["dpim"]["grade"] in ("A", "B", "C", "U", "X")
    assert row["dpim"]["front"] in ("BUY", "SELL", "MID", "?")
    assert "reason" in row["dpim"] and "position" in row["dpim"]


def test_data_lists_every_dark_print_including_unknown(monkeypatch):
    monkeypatch.delenv("SQRC_DPIM_SHADOW", raising=False)
    monkeypatch.setattr(lw, "kick_market_refresh", lambda: None)
    src = lw.Demo()
    payload = lw.live_state_payload(src)
    dark = payload["dark"]
    assert dark
    assert all(r.get("money", 0) >= 1e6 for r in dark)
    assert all("dpim" in r for r in dark)
    assert all("side" in r and "dark" in r for r in dark)
    unknown = [r for r in dark if (r.get("dark") or {}).get("dir") not in ("buy", "sell")
               or (r.get("dpim") or {}).get("front") in ("?", "MID")]
    assert unknown, "方向不明的 ? 也必须出现在列表里"
    watch = [r for r in src.tape.dark.all() if float(r.get("money") or 0) >= 1e6]
    allow = set(lw.current_watchlist())
    visible_src = [r for r in watch if str(r.get("ticker") or "").upper() in allow]
    assert len(dark) == len(visible_src)
    # 四色标签默认打开，不靠 SQRC_DPIM_SHADOW
    assert "if(!(S&&S.dpim_shadow))" not in HTML
    assert "pageDarkLegacy" in HTML  # 旧函数可留，但默认路径不再走它
    old = (ROOT / "scripts" / "live_window.html").read_text(encoding="utf-8")
    assert "last.dpim_shadow" not in old.split("function darkDir")[1].split("function darkWhy")[0]
    assert "mid:'中间价'" in old
    # ≥$1M 且方向不明的单必须出现，这一项不受 SQRC_DPIM_SHADOW 控制
    assert any((r.get("dark") or {}).get("badge") == "?" or (r.get("dark") or {}).get("dir") not in ("buy", "sell") for r in dark)
    src_py = (ROOT / "scripts" / "live_window.py").read_text(encoding="utf-8")
    worker = (ROOT / "quant_lab" / "snapshot_worker.py").read_text(encoding="utf-8")
    assert "fv.dark_big_enough(r)" in src_py and "fv.dark_row_visible(r)" not in src_py
    assert "fv.dark_big_enough(r)" in worker and "fv.dark_row_visible(r)" not in worker


def test_unknown_million_print_visible_with_shadow_on_and_off(monkeypatch):
    monkeypatch.setattr(lw, "kick_market_refresh", lambda: None)
    src = lw.Demo()
    for flag in (None, "1"):
        if flag is None:
            monkeypatch.delenv("SQRC_DPIM_SHADOW", raising=False)
        else:
            monkeypatch.setenv("SQRC_DPIM_SHADOW", flag)
        payload = lw.live_state_payload(src)
        dark = payload["dark"]
        assert any(float(r.get("money") or 0) >= 1e6 and (
            (r.get("dark") or {}).get("dir") not in ("buy", "sell")
            or (r.get("dpim") or {}).get("front") in ("?", "MID")
        ) for r in dark)


def test_totals_partition_buy_sell_mid_unknown_without_double_count():
    rows = [
        {"ticker": "SPY", "money": 3e6, "dpim": {"grade": "A", "side": 1, "front": "BUY"}},
        {"ticker": "SPY", "money": 2e6, "dpim": {"grade": "B", "side": -1, "front": "SELL"}},
        {"ticker": "SPY", "money": 4e6, "dpim": {"grade": "U", "side": 0, "front": "?"}},
        {"ticker": "SPY", "money": 5e6, "dpim": {"grade": "C", "side": 0, "front": "MID", "tick_side": 1}},
        {"ticker": "SPY", "money": 1e6, "dpim": {"grade": "X", "side": 0, "front": "?"}},
    ]
    buckets = {"BUY": 0.0, "SELL": 0.0, "MID": 0.0, "?": 0.0}
    for r in rows:
        buckets[r["dpim"]["front"]] += r["money"]
    assert buckets == {"BUY": 3e6, "SELL": 2e6, "MID": 5e6, "?": 5e6}
    assert sum(buckets.values()) == sum(r["money"] for r in rows)
    # C 的 tick 不得计入 BUY/SELL
    assert buckets["BUY"] + buckets["SELL"] == 5e6


def test_api_dpim_agg_splits_unknown_reasons(tmp_path, monkeypatch):
    from quant_lab import dpim_store as st
    day = "2026-12-31"
    st.merge_prints(tmp_path, day, [
        {"symbol": "SPY", "ns": 1, "trade_id": "x", "price": 100.0, "size": 20000, "notional": 2_000_000,
         "front": "?", "grade": "X", "reason": "outside_spread"},
        {"symbol": "SPY", "ns": 2, "trade_id": "s", "price": 100.0, "size": 20000, "notional": 2_000_000,
         "front": "?", "grade": "U", "reason": "stale_quote"},
        {"symbol": "SPY", "ns": 3, "trade_id": "u", "price": 100.0, "size": 20000, "notional": 2_000_000,
         "front": "?", "grade": "U", "reason": "missing_quote"},
    ])
    monkeypatch.setenv("SQRC_DPIM_STORE", str(tmp_path))
    monkeypatch.setattr(lw, "kick_market_refresh", lambda: None)
    srv = lw.server(lw.Demo(), 0)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    try:
        req = urllib.request.Request(
            f"http://127.0.0.1:{srv.server_port}/api/dpim/agg?day={day}",
            headers={"Host": f"127.0.0.1:{srv.server_port}"})
        data = json.loads(urllib.request.urlopen(req, timeout=20).read())
        row = next(r for r in data["rows"] if r["symbol"] == "SPY")
        assert row["X"] == 2_000_000 and row["stale"] == 2_000_000 and row["U"] == 2_000_000
    finally:
        srv.shutdown()
        srv.server_close()
        lw.stop_data_publisher()


def test_api_dpim_rejects_bad_day_and_corrupt_store(tmp_path, monkeypatch):
    monkeypatch.setenv("SQRC_DPIM_STORE", str(tmp_path))
    monkeypatch.setattr(lw, "kick_market_refresh", lambda: None)
    (tmp_path / "2026-12-31.sqlite").write_bytes(b"not a database")
    srv = lw.server(lw.Demo(), 0)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    try:
        host = {"Host": f"127.0.0.1:{srv.server_port}"}
        bad = urllib.request.Request(f"http://127.0.0.1:{srv.server_port}/api/dpim/agg?day=../etc/passwd", headers=host)
        try:
            urllib.request.urlopen(bad, timeout=10)
            raise AssertionError("bad day must fail")
        except urllib.error.HTTPError as exc:
            assert exc.code == 400
        corrupt = urllib.request.Request(f"http://127.0.0.1:{srv.server_port}/api/dpim/agg?day=2026-12-31", headers=host)
        try:
            urllib.request.urlopen(corrupt, timeout=10)
            raise AssertionError("corrupt sqlite must fail")
        except urllib.error.HTTPError as exc:
            assert exc.code == 500
    finally:
        srv.shutdown()
        srv.server_close()
        lw.stop_data_publisher()


def test_after_close_label_overlays_live_unknown(monkeypatch, tmp_path):
    from quant_lab.dpim_labels import merge_labels, print_key
    monkeypatch.delenv("SQRC_DPIM_SHADOW", raising=False)
    monkeypatch.setattr(lw, "kick_market_refresh", lambda: None)
    src = lw.Demo()
    payload = lw.live_state_payload(src)
    target = next(r for r in payload["dark"] if (r.get("dpim") or {}).get("front") == "?")
    from datetime import datetime
    from zoneinfo import ZoneInfo
    day = datetime.fromtimestamp(int(target["ns"]) / 1e9, tz=ZoneInfo("America/New_York")).date().isoformat()
    labels = tmp_path / "labels"
    row = {"ticker": target.get("ticker"), "ns": target.get("ns"), "price": target.get("price"),
           "size": target.get("size"), "trade_id": target.get("trade_id") or target.get("id") or "",
           "front": "BUY", "grade": "A"}
    row["key"] = print_key(row)
    merge_labels(labels, day, [row])
    monkeypatch.setenv("SQRC_DPIM_LABELS", str(labels))
    again = lw.live_state_payload(src)
    hit = next(r for r in again["dark"] if r.get("ns") == target.get("ns") and r.get("ticker") == target.get("ticker"))
    assert hit["dpim"]["front"] == "BUY" and hit["dpim"]["source"] == "after_close"


def test_slim_dark_keeps_trade_id_and_exchange():
    from quant_lab import live_tape as lt
    slim = lt.slim_dark({"id": 7, "ns": 1, "time": "10:00:00", "ticker": "SPY", "price": 100.1,
                         "size": 20000, "money": 2e6, "when": "", "side": "unk", "ultra": False,
                         "trade_id": "abc", "exchange": "D", "at": "2026-12-31T15:00:00Z"})
    assert slim["trade_id"] == "abc" and slim["exchange"] == "D"


def test_after_close_labels_match_real_slim_dark_rows(tmp_path, monkeypatch):
    from quant_lab import live_tape as lt
    import dpim_backfill as bf
    from datetime import datetime
    from zoneinfo import ZoneInfo

    day = "2026-12-31"
    dark = tmp_path / "dark"
    dark.mkdir()
    rows = []
    base = int(datetime(2026, 12, 31, 10, 0, tzinfo=ZoneInfo("America/New_York")).timestamp() * 1_000_000_000)
    for i in range(200):
        ns = base + i * 2_000_000_000
        rows.append({"ticker": "SPY", "ns": ns, "time": "10:00:00", "price": 100.10, "size": 20000,
                     "money": 2_002_000, "conditions": ["@"], "when": "", "trade_id": f"t{i}",
                     "exchange": "D", "side": "unk"})
    (dark / f"{day}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")

    def quotes(symbol, start_ns, end_ns, session=None):
        out = []
        for r in rows:
            if start_ns <= r["ns"] <= end_ns + 1:
                out.append({"t": datetime.fromtimestamp((r["ns"] - 200_000_000) / 1e9, tz=ZoneInfo("UTC")).isoformat(),
                            "bp": "99.90", "ap": "100.10"})
        return out

    monkeypatch.setattr(bf, "fetch_quotes_window", quotes)
    monkeypatch.setattr(bf, "fetch_trades_window", lambda *a, **k: [])
    monkeypatch.setattr(bf.ad, "has_keys", lambda: True)
    labels = tmp_path / "labels"
    got = bf.backfill(tmp_path, labels, allow_network=True, now_ns=base + 3600 * 1_000_000_000, days=[day])
    assert got["written"] == 200

    slim = [lt.slim_dark(r | {"id": i, "ultra": False}) for i, r in enumerate(rows)]
    assert all(r.get("trade_id") for r in slim)
    monkeypatch.setenv("SQRC_DPIM_LABELS", str(labels))
    payload = lw.attach_flow_views({"dark": slim, "options": [], "day": day, "dark_total": []})
    matched = [r for r in payload["dark"] if (r.get("dpim") or {}).get("source") == "after_close"
               and (r.get("dpim") or {}).get("front") == "BUY"]
    assert len(matched) / len(payload["dark"]) >= 0.99


def test_attach_flow_views_label_overlay_stays_near_baseline(tmp_path, monkeypatch):
    import time
    from quant_lab import live_tape as lt
    from quant_lab.dpim_labels import merge_labels, print_key

    day = "2026-12-31"
    base = 1_798_714_800_000_000_000
    rows = []
    for i in range(2000):
        rows.append(lt.slim_dark({"id": i, "ns": base + i * 1_000_000, "time": "10:00:00", "ticker": "SPY",
                                  "price": 100.10, "size": 20000, "money": 2_002_000, "when": "",
                                  "side": "unk", "ultra": False, "trade_id": f"t{i}", "exchange": "D",
                                  "conditions": ["@"]}))
    labels = []
    for i in range(5000):
        item = {"ticker": "SPY", "ns": base + i * 1_000_000, "price": 100.10, "size": 20000,
                "trade_id": f"t{i}", "front": "BUY", "grade": "A"}
        item["key"] = print_key(item)
        labels.append(item)
    folder = tmp_path / "labels"
    merge_labels(folder, day, labels)

    def fresh():
        return {"dark": [dict(r) for r in rows], "options": [], "day": day, "dark_total": []}

    monkeypatch.delenv("SQRC_DPIM_LABELS", raising=False)
    lw.attach_flow_views(fresh())
    monkeypatch.setenv("SQRC_DPIM_LABELS", str(folder))
    # First overlay pays for reading the label file. Time the steady path the page uses.
    lw.attach_flow_views(fresh())
    bare_runs, label_runs, labeled = [], [], None
    for _ in range(5):
        monkeypatch.delenv("SQRC_DPIM_LABELS", raising=False)
        state = fresh()
        t0 = time.perf_counter()
        lw.attach_flow_views(state)
        bare_runs.append(time.perf_counter() - t0)
        monkeypatch.setenv("SQRC_DPIM_LABELS", str(folder))
        state = fresh()
        t1 = time.perf_counter()
        labeled = lw.attach_flow_views(state)
        label_runs.append(time.perf_counter() - t1)
    bare = sorted(bare_runs)[2]
    with_labels = sorted(label_runs)[2]
    assert with_labels <= max(bare * 1.2, bare + 0.05)
    hit = sum(1 for r in labeled["dark"] if (r.get("dpim") or {}).get("source") == "after_close")
    assert hit >= 1980


def test_demo_http_data_has_dpim(monkeypatch):
    monkeypatch.setenv("SQRC_DPIM_SHADOW", "1")
    monkeypatch.setattr(lw, "kick_market_refresh", lambda: None)
    src = lw.Demo()
    srv = lw.server(src, 0)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    try:
        req = urllib.request.Request(f"http://127.0.0.1:{srv.server_port}/data",
                                     headers={"Host": f"127.0.0.1:{srv.server_port}"})
        data = json.loads(urllib.request.urlopen(req, timeout=20).read())
        assert data["dark"] and all("dpim" in r and r["dpim"].get("front") in ("BUY", "SELL", "MID", "?") for r in data["dark"])
        assert len(data["dark"]) == len([r for r in data["dark"] if r.get("money", 0) >= 1e6])
    finally:
        srv.shutdown()
        srv.server_close()
        lw.stop_data_publisher()


def _unknown_dark(trade_id: str, ns: int = 1_798_714_800_000_000_000) -> dict:
    from quant_lab import live_tape as lt
    return lt.slim_dark({"id": 1, "ns": ns, "time": "10:00:00", "ticker": "SPY", "price": 100.10,
                         "size": 20000, "money": 2_002_000, "when": "", "side": "unk", "ultra": False,
                         "trade_id": trade_id, "exchange": "D", "conditions": ["@"]})


def test_overlay_copies_reason_zh_and_skips_mismatched_trade_id(tmp_path, monkeypatch):
    from quant_lab.dpim_labels import merge_labels, overlay_after_close, print_key, label_index

    day = "2026-12-31"
    ns = 1_798_714_800_000_000_000
    labels = tmp_path / "labels"
    kept = {"ticker": "SPY", "ns": ns, "price": 100.10, "size": 20000, "trade_id": "keep",
            "front": "BUY", "grade": "A", "reason": "at_ask", "reason_zh": "卖价成交"}
    kept["key"] = print_key(kept)
    other = {"ticker": "SPY", "ns": ns, "price": 100.10, "size": 20000, "trade_id": "other",
             "front": "SELL", "grade": "A", "reason": "at_bid", "reason_zh": "买价成交"}
    other["key"] = print_key(other)
    merge_labels(labels, day, [kept, other])
    index = label_index(labels, day)

    same = {"ticker": "SPY", "ns": ns, "price": 100.10, "size": 20000, "trade_id": "keep",
            "dpim": {"front": "?", "reason": "missing_quote", "reason_zh": "无报价"}}
    overlay_after_close(same, index)
    assert same["dpim"]["front"] == "BUY" and same["dpim"]["source"] == "after_close"
    assert same["dpim"]["reason_zh"] == "卖价成交"

    mismatch = {"ticker": "SPY", "ns": ns, "price": 100.10, "size": 20000, "trade_id": "keep",
                "dpim": {"front": "?"}}
    poisoned = dict(index)
    poisoned[f"SPY|{ns}|100.1|20000|"] = other
    overlay_after_close(mismatch, poisoned)
    assert mismatch["dpim"]["front"] == "BUY"

    stranger = {"ticker": "SPY", "ns": ns, "price": 100.10, "size": 20000, "trade_id": "missing",
                "dpim": {"front": "?"}}
    overlay_after_close(stranger, poisoned)
    assert stranger["dpim"]["front"] == "?"
    assert stranger["dpim"].get("source") == "live"


def test_resolve_label_day_falls_back_to_trade_et_date():
    from datetime import datetime
    from zoneinfo import ZoneInfo
    from quant_lab.dpim_labels import resolve_label_day

    ns = int(datetime(2026, 12, 31, 10, 0, tzinfo=ZoneInfo("America/New_York")).timestamp() * 1_000_000_000)
    assert resolve_label_day("演示", [{"ns": ns}]) == "2026-12-31"
    assert resolve_label_day("2026-12-30", [{"ns": ns}]) == "2026-12-30"
    assert resolve_label_day("", [{"ns": ns}]) == "2026-12-31"


def _worker_req(day, dark, *, dark_changed=True, option_day=None):
    return {
        "reset": dark_changed,
        "delta_options": [],
        "order_ids": [],
        "options_sig": (0, 0, 0),
        "day": day,
        "option_day": option_day if option_day is not None else day,
        "watchlist": ["SPY"],
        "dark_changed": dark_changed,
        "dark_sig": (1, len(dark), day),
        "dark": dark if dark_changed else [],
        "dark_total": [],
        "dark_summary": [],
        "dark_history": [],
        "static_meta": {"base_meta": {}},
        "meta": {"day": day, "option_day": option_day if option_day is not None else day},
    }


def test_snapshot_worker_reoverlays_when_label_file_changes(tmp_path, monkeypatch):
    from quant_lab.dpim_labels import merge_labels, print_key
    from quant_lab import snapshot_worker as sw

    labels = tmp_path / "labels"
    labels.mkdir()
    monkeypatch.setenv("SQRC_DPIM_LABELS", str(labels))
    day = "2026-12-31"
    row = _unknown_dark("t1")
    client = sw.SnapshotWorkerClient()
    try:
        first = json.loads(client.build_bytes(_worker_req(day, [row])))
        assert first["dark"][0]["dpim"]["front"] == "?"
        item = {"ticker": "SPY", "ns": row["ns"], "price": row["price"], "size": row["size"],
                "trade_id": "t1", "front": "BUY", "grade": "A", "reason": "at_ask", "reason_zh": "卖价成交"}
        item["key"] = print_key(item)
        merge_labels(labels, day, [item])
        second = json.loads(client.build_bytes(_worker_req(day, [row], dark_changed=False)))
        assert second["dark"][0]["dpim"]["front"] == "BUY"
        assert second["dark"][0]["dpim"]["source"] == "after_close"
        assert second["dark"][0]["dpim"]["reason_zh"] == "卖价成交"
    finally:
        client.close()


def test_snapshot_worker_falls_back_to_trade_day_when_option_day_is_not_a_date(tmp_path, monkeypatch):
    from datetime import datetime
    from zoneinfo import ZoneInfo
    from quant_lab.dpim_labels import merge_labels, print_key
    from quant_lab import snapshot_worker as sw

    ns = int(datetime(2026, 12, 31, 10, 0, tzinfo=ZoneInfo("America/New_York")).timestamp() * 1_000_000_000)
    labels = tmp_path / "labels"
    row = _unknown_dark("t9", ns=ns)
    item = {"ticker": "SPY", "ns": ns, "price": row["price"], "size": row["size"],
            "trade_id": "t9", "front": "SELL", "grade": "A", "reason_zh": "买价成交"}
    item["key"] = print_key(item)
    merge_labels(labels, "2026-12-31", [item])
    monkeypatch.setenv("SQRC_DPIM_LABELS", str(labels))
    client = sw.SnapshotWorkerClient()
    try:
        req = _worker_req("", [row], option_day="演示")
        req["meta"] = {"day": "演示", "option_day": "演示"}
        got = json.loads(client.build_bytes(req))
        assert got["dark"][0]["dpim"]["front"] == "SELL"
        assert got["dark"][0]["dpim"]["source"] == "after_close"
    finally:
        client.close()

