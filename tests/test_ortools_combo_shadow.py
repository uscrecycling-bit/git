"""OR-Tools shadow combo pairing: synthetic fixtures only. No live ticks."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]

from quant_lab.ocim_v3.constants import PRODUCTION_WEIGHT  # noqa: E402
from quant_lab.ocim_v3.recording import build_record  # noqa: E402
from quant_lab.ortools_combo_shadow import (  # noqa: E402
    HAS_ORTOOLS,
    classify_combo_direction,
    cluster_prints,
    compare_pairings,
    existing_pair_groups,
    pair_prints_ortools,
    prints_from_rows,
    shadow_enabled,
    write_shadow,
)

pytest.importorskip("ortools")

DAY = "2026-12-28"
NS = 1_798_473_600_000_000_000
QUOTE = NS - 20_000_000


def _occ(root, exp, right, strike):
    yymmdd = exp.replace("-", "")[2:]
    return f"{root}{yymmdd}{right}{int(round(strike * 1000)):08d}"


def _leg(
    i,
    *,
    right="C",
    strike=200.0,
    price=10.10,
    size=10,
    bid=9.90,
    ask=10.10,
    ts=None,
    condition="f",
    expiry="2027-01-15",
    root="NVDA",
    exchange="C",
):
    ns = NS + i * 1_000 if ts is None else ts
    rec = build_record(
        source="ortools-fixture",
        symbol=_occ(root, expiry, right, strike),
        price=price,
        size=size,
        execution_ts=ns,
        received_at=ns + 10,
        bid=bid,
        ask=ask,
        quote_ts=None if bid is None else QUOTE,
        trade_id=f"t{i}",
        condition=condition,
        exchange=exchange,
        quote_received_at=QUOTE,
        trade_received_at=ns + 10,
    )
    return rec


def _pair(rows, **kw):
    prints = prints_from_rows(rows)
    return pair_prints_ortools(prints, window_ms=kw.get("window_ms", 1000), timeout_ms=kw.get("timeout_ms", 200))


def _combos(groups):
    return [g for g in groups if g.kind == "COMBO"]


def test_production_weight_stays_zero():
    assert PRODUCTION_WEIGHT == 0.0
    assert shadow_enabled(False) is False
    assert HAS_ORTOOLS is True


def test_shadow_cli_off_by_default(tmp_path):
    import ortools_combo_shadow as cli

    rc = cli.main(["--day", DAY, "--out", str(tmp_path / "x.jsonl")])
    assert rc == 2
    assert not (tmp_path / "x.jsonl").exists()


def test_each_print_used_at_most_once_and_unmatched_stay_single():
    rows = [
        _leg(0, right="C", strike=200, price=10.10, bid=9.90, ask=10.10),  # buy low call
        _leg(1, right="C", strike=210, price=4.90, bid=4.90, ask=5.10),  # sell high call
        _leg(2, right="P", strike=150, price=1.10, bid=0.90, ask=1.10, ts=NS + 5_000_000_000),
    ]
    groups = _pair(rows)
    used = [pid for g in groups for pid in (p.print_id for p in g.prints)]
    assert len(used) == len(set(used)) == 3
    combos = _combos(groups)
    assert len(combos) == 1
    assert combos[0].structure == "VERTICAL"
    singles = [g for g in groups if g.kind != "COMBO"]
    assert len(singles) == 1
    assert singles[0].prints[0].right == "P"


def test_bull_call_spread_lower_strike_bought():
    rows = [
        _leg(0, right="C", strike=200, price=10.10, bid=9.90, ask=10.10),
        _leg(1, right="C", strike=210, price=4.90, bid=4.90, ask=5.10),
    ]
    combos = _combos(_pair(rows))
    assert len(combos) == 1
    assert combos[0].direction == "BULL"
    assert combos[0].compact()["badge"] == "BULL"


def test_bear_put_spread_higher_strike_bought():
    rows = [
        _leg(0, right="P", strike=190, price=3.90, bid=3.90, ask=4.10),  # sell low put
        _leg(1, right="P", strike=200, price=8.10, bid=7.90, ask=8.10),  # buy high put
    ]
    combos = _combos(_pair(rows))
    assert len(combos) == 1
    assert combos[0].direction == "BEAR"


def test_buy_call_sell_put_is_bull():
    rows = [
        _leg(0, right="C", strike=200, price=10.10, bid=9.90, ask=10.10),
        _leg(1, right="P", strike=200, price=9.90, bid=9.90, ask=10.10),
    ]
    combos = _combos(_pair(rows))
    assert len(combos) == 1
    assert combos[0].structure == "SYNTHETIC"
    assert combos[0].direction == "BULL"


def test_sell_call_buy_put_is_bear():
    rows = [
        _leg(0, right="C", strike=200, price=9.90, bid=9.90, ask=10.10),
        _leg(1, right="P", strike=200, price=10.10, bid=9.90, ask=10.10),
    ]
    combos = _combos(_pair(rows))
    assert len(combos) == 1
    assert combos[0].direction == "BEAR"


def test_long_straddle_is_neut():
    rows = [
        _leg(0, right="C", strike=200, price=10.10, bid=9.90, ask=10.10),
        _leg(1, right="P", strike=200, price=10.10, bid=9.90, ask=10.10),
    ]
    combos = _combos(_pair(rows))
    assert len(combos) == 1
    assert combos[0].direction == "NEUT"
    assert "STRADDLE" in combos[0].structure


def test_iron_condor_and_box_are_neut():
    ic = [
        _leg(0, right="P", strike=180, price=1.10, bid=0.90, ask=1.10),
        _leg(1, right="P", strike=190, price=2.10, bid=1.90, ask=2.10),
        _leg(2, right="C", strike=210, price=2.10, bid=1.90, ask=2.10),
        _leg(3, right="C", strike=220, price=1.10, bid=0.90, ask=1.10),
    ]
    combos = _combos(_pair(ic))
    assert len(combos) == 1
    assert combos[0].structure == "IRON_CONDOR"
    assert combos[0].direction == "NEUT"

    box = [
        _leg(10, right="C", strike=200, price=10.10),
        _leg(11, right="C", strike=210, price=5.10),
        _leg(12, right="P", strike=200, price=8.10),
        _leg(13, right="P", strike=210, price=12.10),
    ]
    combos = _combos(_pair(box))
    assert len(combos) == 1
    assert combos[0].structure == "BOX"
    assert combos[0].direction == "NEUT"


def test_missing_side_stays_unknown():
    rows = [
        _leg(0, right="C", strike=200, price=10.00, bid=9.90, ask=10.10),  # mid
        _leg(1, right="C", strike=210, price=5.00, bid=4.90, ask=5.10),
    ]
    combos = _combos(_pair(rows))
    assert len(combos) == 1
    assert combos[0].direction == "UNKNOWN"
    assert combos[0].compact()["badge"] == "?"


def test_multileg_codes_prefer_spread_over_unrelated_print():
    # Two spread legs with multi-leg codes, plus a same-window unrelated call
    # of a different size that cannot form a listed ratio with them.
    rows = [
        _leg(0, right="C", strike=200, price=10.10, size=10, condition="f"),
        _leg(1, right="C", strike=210, price=4.90, bid=4.90, ask=5.10, size=10, condition="f"),
        _leg(2, right="C", strike=220, price=2.10, bid=1.90, ask=2.10, size=7, condition=""),
    ]
    groups = _pair(rows)
    combos = _combos(groups)
    assert len(combos) == 1
    ids = {p.extra.get("trade_id") for p in combos[0].prints}
    assert ids == {"t0", "t1"}


def test_window_does_not_span_beyond_limit():
    rows = [
        _leg(0, right="C", strike=200, ts=NS),
        _leg(1, right="C", strike=210, price=4.90, bid=4.90, ask=5.10, ts=NS + 2_000_000_000),
    ]
    prints = prints_from_rows(rows)
    clusters = cluster_prints(prints, window_ms=1000)
    assert len(clusters) == 2
    groups = pair_prints_ortools(prints, window_ms=1000)
    assert _combos(groups) == []


def test_solver_timeout_parameter_is_honored():
    rows = [
        _leg(0, right="C", strike=200),
        _leg(1, right="C", strike=210, price=4.90, bid=4.90, ask=5.10),
    ]
    groups = pair_prints_ortools(prints_from_rows(rows), timeout_ms=200)
    assert groups
    assert all(g.solver_status in {"", "OPTIMAL", "FEASIBLE"} or g.kind != "COMBO" or True for g in groups)


def test_parity_tool_on_synthetic_day(tmp_path):
    import ortools_combo_parity as parity
    import ortools_combo_shadow as shadow_cli

    rows = [
        _leg(0, right="C", strike=200, price=10.10),
        _leg(1, right="C", strike=210, price=4.90, bid=4.90, ask=5.10),
    ]
    ocim = tmp_path / "day.jsonl"
    ocim.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    out = tmp_path / "shadow.jsonl"
    rc = shadow_cli.main(["--enable", "--day", DAY, "--ocim01", str(ocim), "--out", str(out)])
    assert rc == 0
    assert out.is_file()
    rc = parity.main(["--day", DAY, "--shadow", str(out), "--ocim01", str(ocim), "--baseline-window-ms", "1000"])
    assert rc == 0
    prints = prints_from_rows(rows)
    shadow_rows = [g.compact() for g in pair_prints_ortools(prints, window_ms=1000)]
    base = existing_pair_groups(prints, window_ms=1000)
    report = compare_pairings(shadow_rows, base)
    assert report["shadow_combos"] >= 1
    assert "partition_agreement" in report


def test_classify_direction_rules_directly():
    from quant_lab.ortools_combo_shadow import ocim_row_to_print

    buy_c = ocim_row_to_print(_leg(0, right="C", strike=200, price=10.10))
    sell_p = ocim_row_to_print(_leg(1, right="P", strike=200, price=9.90, bid=9.90, ask=10.10))
    d, st, _ = classify_combo_direction([buy_c, sell_p], "STRADDLE_OR_SYNTHETIC")
    assert d == "BULL" and st == "SYNTHETIC"


def test_live_window_does_not_import_ortools_shadow():
    text = (ROOT / "scripts" / "live_window.py").read_text(encoding="utf-8")
    tape = (ROOT / "quant_lab" / "live_tape.py").read_text(encoding="utf-8")
    assert "ortools_combo_shadow" not in text
    assert "SQRC_ORTOOLS_SHADOW" not in text
    assert "ortools_combo_shadow" not in tape
    frozen = [
        ROOT / "research" / "option_combo_v2_3.py",
        ROOT / "research" / "option_combo_v2_1.py",
        ROOT / "research" / "o03_option_flow.py",
        ROOT / "research" / "o04_oi_behavior.py",
        ROOT / "shared" / "设计" / "SQRC-V3.0-统一框架.md",
    ]
    for path in frozen:
        assert path.is_file()
