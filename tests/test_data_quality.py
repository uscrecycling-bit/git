"""Pandera data-quality gate: each hard rule, chunked IO, jsonl.zst / parquet."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]

from quant_lab.data_quality import (  # noqa: E402
    CHUNK_ROWS,
    PRODUCTION_WEIGHT,
    discover_table_paths,
    resolve_dq_mode,
    restore_failed_tables,
    validate_table,
)
from quant_lab.ocim_v3.constants import PRODUCTION_WEIGHT as OCIM_WEIGHT  # noqa: E402
from quant_lab.ocim_v3.recording import build_record  # noqa: E402

import data_quality_check as cli  # noqa: E402

DAY = "2026-12-23"
NS = 1_766_505_600_000_000_000  # 2026-12-23 15:00 ET-ish; exact clock is unused
SYM = "NVDA270115C00200000"


def _ocim(**kw):
    rec = build_record(
        source="test",
        symbol=SYM,
        price=10.10,
        size=1500,
        execution_ts=NS,
        received_at=NS + 50_000_000,
        condition="f",
        exchange="C",
        trade_id="t-1",
        bid=9.90,
        ask=10.10,
        bid_size=12,
        ask_size=15,
        quote_ts=NS - 80_000_000,
        underlying="NVDA",
        underlying_price=200.0,
        iv=0.42,
        delta=0.51,
        greeks_asof=NS - 80_000_000,
    )
    rec.update(kw)
    return rec


def _write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")


def _ocim_root(tmp_path: Path, rows: list[dict], name: str = f"{DAY}.jsonl") -> Path:
    folder = tmp_path / "data" / "live_window" / "ocim01"
    _write_jsonl(folder / name, rows)
    return tmp_path


def _rules(report: dict) -> set[str]:
    return set(report["violations"])


def test_production_weight_stays_zero():
    assert PRODUCTION_WEIGHT == 0.0
    assert OCIM_WEIGHT == 0.0


def test_good_ocim_row_passes(tmp_path):
    root = _ocim_root(tmp_path, [_ocim()])
    report = validate_table(root, DAY, "option_ocim_trades")
    assert report["hard_fail"] is False
    assert report["rows"] == 1
    assert report["chunks"] == 1


@pytest.mark.parametrize(
    "patch, rule",
    [
        ({"price": 0}, "greater_than(0)"),
        ({"price": -1.2}, "greater_than(0)"),
        ({"size": 0}, "greater_than(0)"),
        ({"symbol": "NOT_OCC"}, "valid_occ_symbol"),
        ({"quote_ts": NS + 10, "bid": 9.9, "ask": 10.1, "quote_quality": "CAUSAL_OK"}, "causal_quote_ts"),
        ({"bid": 10.5, "ask": 10.1, "quote_ts": NS - 10, "quote_quality": "CAUSAL_OK"}, "bid_le_ask"),
        ({"quote_age_ms": -3.0, "quote_ts": NS - 10, "bid": 9.9, "ask": 10.1, "quote_quality": "CAUSAL_OK"}, "quote_age_ms_ge_0"),
        ({"underlying_price": 0}, "underlying_price_gt_0"),
        ({"iv": 9.9}, "iv_sane"),
        ({"delta": 1.8}, "delta_sane"),
        ({"side": "SIDEWAYS"}, "side_allowed"),
        ({"dir_source": "MADE_UP"}, "dir_source_allowed"),
    ],
)
def test_ocim_hard_rules(tmp_path, patch, rule):
    rec = _ocim()
    rec.update(patch)
    if patch.get("quote_ts", 0) > NS:
        rec["quote_quality"] = "CAUSAL_OK"
        rec["bid"] = rec.get("bid") or 9.9
        rec["ask"] = rec.get("ask") or 10.1
    root = _ocim_root(tmp_path, [rec])
    report = validate_table(root, DAY, "option_ocim_trades")
    assert report["hard_fail"] is True
    matched = [name for name in _rules(report) if rule in name or name == rule]
    assert matched, report["violations"]
    sample_rule = report["violations"][matched[0]]
    assert sample_rule["count"] >= 1
    assert sample_rule["samples"]


def test_ocim_missing_exchange_column_is_hard(tmp_path):
    rec = _ocim()
    rec.pop("exchange")
    rec.pop("condition")
    root = _ocim_root(tmp_path, [rec])
    report = validate_table(root, DAY, "option_ocim_trades")
    assert report["hard_fail"] is True
    assert "missing_column:exchange" in report["violations"]
    assert "missing_column:condition" in report["violations"]


def test_ocim_null_exchange_is_soft_not_hard(tmp_path):
    rec = _ocim()
    rec["exchange"] = None
    rec["underlying"] = "NVDA"
    root = _ocim_root(tmp_path, [rec] * 12)
    report = validate_table(root, DAY, "option_ocim_trades")
    assert report["hard_fail"] is False
    assert report["session"]["missing_exchange"] == 12


def test_future_quote_age_without_attached_quote_is_not_hard(tmp_path):
    rec = _ocim()
    rec["quote_ts"] = None
    rec["bid"] = None
    rec["ask"] = None
    rec["quote_quality"] = "FUTURE"
    rec["quote_age_ms"] = -12.0
    root = _ocim_root(tmp_path, [rec])
    report = validate_table(root, DAY, "option_ocim_trades")
    assert "quote_age_ms_ge_0" not in report["violations"]
    assert "causal_quote_ts" not in report["violations"]


def test_chunked_validation_does_not_need_full_day(tmp_path):
    rows = [_ocim(trade_id=f"t-{i}", price=10.10 + (i % 3) * 0.01) for i in range(25)]
    rows[7]["price"] = -1
    rows[19]["symbol"] = "BAD"
    root = _ocim_root(tmp_path, rows)
    report = validate_table(root, DAY, "option_ocim_trades", chunk_rows=10)
    assert report["chunks"] == 3
    assert report["rows"] == 25
    assert report["hard_fail"] is True
    assert report["violations"]["greater_than(0)"]["count"] >= 1
    assert report["violations"]["valid_occ_symbol"]["count"] >= 1


def test_reads_jsonl_zst_and_parquet(tmp_path):
    zstandard = pytest.importorskip("zstandard")
    pyarrow = pytest.importorskip("pyarrow")
    import pyarrow.parquet as pq

    rec = _ocim()
    live = tmp_path / "data" / "live_window" / "ocim01"
    live.mkdir(parents=True)
    raw = (json.dumps(rec) + "\n").encode("utf-8")
    (live / f"{DAY}.jsonl.zst").write_bytes(zstandard.ZstdCompressor().compress(raw))
    found = discover_table_paths(tmp_path, DAY, "option_ocim_trades")
    assert any(p.name.endswith(".jsonl.zst") for p in found)
    report = validate_table(tmp_path, DAY, "ocim01")
    assert report["hard_fail"] is False and report["rows"] == 1

    archive = tmp_path / "option_ocim_trades"
    archive.mkdir()
    pq.write_table(pyarrow.Table.from_pylist([rec]), archive / f"{DAY}.parquet")
    found = discover_table_paths(tmp_path, DAY, "option_ocim_trades")
    assert found[0].suffix == ".parquet"
    report = validate_table(tmp_path, DAY, "option_ocim_trades", chunk_rows=1)
    assert report["hard_fail"] is False and report["rows"] == 1


def _ticket(**kw):
    row = {
        "日期": DAY,
        "时间": "10:07:54.123",
        "代码": "NVDA",
        "单子": "BUY CALL",
        "标注": "",
        "合计金额": 1_500_000,
        "现价": 200.0,
        "腿数": 1,
        "合约": SYM,
        "完整单子": "BUY",
    }
    row.update(kw)
    return row


def test_tickets_rules(tmp_path):
    box = tmp_path / "option_tickets"
    box.mkdir()
    pd.DataFrame([_ticket()]).to_csv(box / f"{DAY}.csv", index=False)
    ok = validate_table(tmp_path, DAY, "option_tickets")
    assert ok["hard_fail"] is False

    pd.DataFrame([_ticket(合计金额=0)]).to_csv(box / f"{DAY}.csv", index=False)
    bad = validate_table(tmp_path, DAY, "tickets")
    assert bad["hard_fail"] is True

    pd.DataFrame([_ticket(腿数=0)]).to_csv(box / f"{DAY}.csv", index=False)
    assert validate_table(tmp_path, DAY, "option_tickets")["hard_fail"] is True

    pd.DataFrame([_ticket(现价=-2)]).to_csv(box / f"{DAY}.csv", index=False)
    assert validate_table(tmp_path, DAY, "option_tickets")["hard_fail"] is True

    pd.DataFrame([_ticket(合约="NOT_OCC")]).to_csv(box / f"{DAY}.csv", index=False)
    report = validate_table(tmp_path, DAY, "option_tickets")
    assert report["hard_fail"] is True
    assert "valid_occ_legs" in report["violations"]


def _dark(**kw):
    row = {
        "日期": DAY,
        "时间": "10:07:54.123",
        "代码": "NVDA",
        "时段": "盘中",
        "价格": 200.0,
        "股数": 6000,
        "成交额": 1_200_000,
        "条件码": "",
        "作废": "",
        "买价": 199.9,
        "卖价": 200.1,
        "推断方向": "偏买",
        "方向来源": "NBBO",
    }
    row.update(kw)
    return row


def test_darkpool_side_and_dir_source(tmp_path):
    box = tmp_path / "darkpool_trades"
    box.mkdir()
    pd.DataFrame([_dark()]).to_csv(box / f"{DAY}.csv", index=False)
    assert validate_table(tmp_path, DAY, "darkpool_trades")["hard_fail"] is False

    pd.DataFrame([_dark(推断方向="HOLD")]).to_csv(box / f"{DAY}.csv", index=False)
    report = validate_table(tmp_path, DAY, "dark")
    assert report["hard_fail"] is True
    assert "side_allowed" in report["violations"]

    pd.DataFrame([_dark(方向来源="GUESS")]).to_csv(box / f"{DAY}.csv", index=False)
    report = validate_table(tmp_path, DAY, "darkpool_trades")
    assert "dir_source_allowed" in report["violations"]

    live = tmp_path / "data" / "live_window" / "dark"
    _write_jsonl(live / f"{DAY}.jsonl", [{
        "ticker": "NVDA", "price": 200.0, "size": 6000, "side": "BUY",
        "dir_source": "HIST_NBBO", "delayed": True, "bid": 199.9, "ask": 200.1,
    }])
    # archive csv still present; write a clean archive so live is not mixed with HOLD
    pd.DataFrame([_dark()]).to_csv(box / f"{DAY}.csv", index=False)
    mixed = validate_table(tmp_path, DAY, "darkpool_trades")
    assert mixed["rows"] >= 1
    live_only = validate_table(tmp_path, DAY, "darkpool_trades", paths=[live / f"{DAY}.jsonl"])
    assert live_only["hard_fail"] is False
    assert live_only["session"]["delayed"] == 1

    bad_live = validate_table(
        tmp_path, DAY, "darkpool_trades",
        paths=[live / f"{DAY}.jsonl"],
    )
    rows = [{
        "ticker": "NVDA", "price": 200.0, "size": 6000, "side": "MAYBE",
        "dir_source": "TICK", "delayed": "Delayed",
    }]
    _write_jsonl(live / f"{DAY}.jsonl", rows)
    report = validate_table(tmp_path, DAY, "darkpool_trades", paths=[live / f"{DAY}.jsonl"])
    assert report["hard_fail"] is True
    assert "side_allowed" in report["violations"]
    assert bad_live["hard_fail"] is False


def test_open_interest_rules(tmp_path):
    box = tmp_path / "option_oi"
    box.mkdir()
    pd.DataFrame([{"合约": SYM, "OI日期": DAY, "OI": 1200}]).to_csv(box / "history.csv", index=False)
    ok = validate_table(tmp_path, DAY, "open_interest")
    assert ok["hard_fail"] is False and ok["rows"] == 1

    pd.DataFrame([{"合约": SYM, "OI日期": DAY, "OI": -5}]).to_csv(box / "history.csv", index=False)
    assert validate_table(tmp_path, DAY, "oi")["hard_fail"] is True

    pd.DataFrame([{"合约": "BAD", "OI日期": DAY, "OI": 10}]).to_csv(box / "history.csv", index=False)
    report = validate_table(tmp_path, DAY, "option_oi")
    assert "valid_occ_symbol" in report["violations"]

    pd.DataFrame([{
        "日期": DAY, "代码": "NVDA", "合约": SYM, "到期": "2027-01-15", "类型": "看涨",
        "行权价": 200, "笔数": 1, "大单张数": 1500, "成交额": 1_500_000, "组合": "",
        "看多": 1_500_000, "看空": 0, "前OI": 100, "后OI": 1600, "变化": 1500, "推断": "新开仓",
    }]).to_csv(box / f"{DAY}.csv", index=False)
    pd.DataFrame([{"合约": SYM, "OI日期": DAY, "OI": 1200}]).to_csv(box / "history.csv", index=False)
    both = validate_table(tmp_path, DAY, "open_interest")
    assert both["hard_fail"] is False and both["rows"] == 2


def test_option_trades_csv_causality(tmp_path):
    """Store writes 报价延迟ms = (quote_ns - trade_ns) / 1e6; causal means <= 0."""
    box = tmp_path / "option_trades"
    box.mkdir()
    trade_ns = 1_766_505_600_000_000_000
    quote_before = trade_ns - 80_000_000
    quote_same = trade_ns
    quote_after = trade_ns + 25_000_000
    delay_before = round((quote_before - trade_ns) / 1_000_000, 1)
    delay_same = round((quote_same - trade_ns) / 1_000_000, 1)
    delay_after = round((quote_after - trade_ns) / 1_000_000, 1)
    assert delay_before == -80.0 and delay_same == 0.0 and delay_after == 25.0
    readme = (ROOT / "scripts" / "option_trades_store.py").read_text(encoding="utf-8")
    assert "q_delay = round((q_ns - ns) / 1_000_000, 1)" in readme
    assert "正数表示报价晚于成交" in readme
    assert "负数表示早于成交" in readme

    row = {
        "日期": DAY, "时间": "10:07:54.123", "代码": "NVDA", "合约": SYM, "到期": "2027-01-15",
        "类型": "看涨", "行权价": 200, "价格": 10.1, "张数": 1500, "成交额": 1_515_000,
        "组合单": "", "条件码": "", "买价": 9.9, "卖价": 10.1, "推断方向": "看多",
        "当日总量": 5000, "成交方式": "", "报价时间": "10:07:54.043", "报价延迟ms": delay_before,
    }
    pd.DataFrame([row]).to_csv(box / f"{DAY}.csv", index=False)
    assert validate_table(tmp_path, DAY, "option_trades")["hard_fail"] is False

    row["报价延迟ms"] = delay_same
    pd.DataFrame([row]).to_csv(box / f"{DAY}.csv", index=False)
    assert validate_table(tmp_path, DAY, "option_trades")["hard_fail"] is False

    row["报价延迟ms"] = delay_after
    pd.DataFrame([row]).to_csv(box / f"{DAY}.csv", index=False)
    report = validate_table(tmp_path, DAY, "option_trades")
    assert report["hard_fail"] is True
    assert "causal_quote_delay" in report["violations"]
    row["报价延迟ms"] = delay_before
    row["买价"] = 10.5
    pd.DataFrame([row]).to_csv(box / f"{DAY}.csv", index=False)
    assert "bid_le_ask" in validate_table(tmp_path, DAY, "option_trades")["violations"]


def test_session_soft_checks_watchlist_and_unknown_share(tmp_path):
    recs = []
    for i in range(12):
        rec = _ocim(trade_id=f"t-{i}")
        rec["underlying"] = "NVDA"
        rec["quote_quality"] = "MISSING"
        rec["side"] = "?"
        recs.append(rec)
    root = _ocim_root(tmp_path, recs)
    report = validate_table(root, DAY, "option_ocim_trades")
    assert report["hard_fail"] is False
    assert "watchlist_coverage" in report["soft"]
    assert "unknown_direction_share" in report["soft"]
    assert "causal_quote_share" in report["soft"]


def test_cli_json_and_restore(tmp_path, monkeypatch):
    rec = _ocim()
    rec["price"] = -4
    root = _ocim_root(tmp_path, [rec])
    out = tmp_path / "report.json"
    code = cli.main(["--root", str(root), "--day", DAY, "--table", "option_ocim_trades", "--json-out", str(out), "--mode", "enforce"])
    assert code == 2
    payload = json.loads(out.read_text(encoding="utf-8"))
    assert payload["hard_fail"] is True
    assert payload["tables"][0]["violations"]
    assert payload["mode"] == "enforce"

    archive = tmp_path / "private"
    live = archive / "option_ocim_trades"
    live.mkdir(parents=True)
    (live / f"{DAY}.jsonl").write_text("{}\n", encoding="utf-8")
    restored = restore_failed_tables(archive, ["option_ocim_trades"])
    assert "option_ocim_trades" in restored
    assert not live.exists()
    assert (archive / "_quarantine" / "option_ocim_trades" / f"{DAY}.jsonl").is_file()


def test_warn_mode_does_not_block_or_quarantine(tmp_path, monkeypatch):
    rec = _ocim()
    rec["price"] = -4
    root = _ocim_root(tmp_path, [rec])
    live = root / "data" / "live_window" / "ocim01" / f"{DAY}.jsonl"
    before = live.read_bytes()
    out = tmp_path / "warn.json"
    monkeypatch.delenv("SQRC_DQ_MODE", raising=False)
    assert resolve_dq_mode() == "warn"
    code = cli.main(["--root", str(root), "--day", DAY, "--table", "option_ocim_trades", "--json-out", str(out), "--restore-on-hard"])
    assert code == 0
    payload = json.loads(out.read_text(encoding="utf-8"))
    assert payload["mode"] == "warn"
    assert payload["hard_fail"] is True
    assert live.read_bytes() == before
    assert not (root / "_quarantine").exists()


def test_cli_requires_day_and_table():
    with pytest.raises(SystemExit):
        cli.main([])


def test_default_chunk_constant():
    assert CHUNK_ROWS >= 1000
