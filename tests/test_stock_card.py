import json

import numpy as np
import pandas as pd

from scripts import stock_card as sc


def bars(n=320, start=100.0, step=0.5):
    days = pd.bdate_range(end="2026-12-24", periods=n)
    c = start + np.arange(n) * step
    return [[str(d.date()) + " 00:00:00-05:00", float(p - 0.2), float(p + 1), float(p - 1), float(p), 1e6] for d, p in zip(days, c, strict=True)]


def m30(rows, k=60):
    return [[r[0].replace("00:00:00", "10:00:00"), *r[1:6]] for r in rows[-k:]]


def frame(rows):
    m = pd.DataFrame([r[:6] for r in rows], columns=["t", "Open", "High", "Low", "Close", "Volume"])
    m.index = pd.to_datetime(m.pop("t"))
    return m


def test_adx_separates_trend_from_range():
    flat = bars(200, 100, 0)
    for i, r in enumerate(flat):
        r[2], r[3] = (101.5, 99.0) if i % 2 else (101.0, 98.5)
    assert sc.adx(sc.daily(bars()))["ADX"].iloc[-1] > 60 and sc.adx(sc.daily(flat))["ADX"].iloc[-1] < 20


def test_profile_and_anchored_price():
    m = frame([["2026-12-21 10:00:00-05:00", 0, 101.0, 100.0, 100.5, 900.0], ["2026-12-22 10:00:00-05:00", 0, 111.0, 110.0, 110.5, 100.0]])
    vol, poc, low, high = sc.profile(m, 11)
    assert abs(vol.sum() - 1000) < 1e-6 and 100 <= poc <= 101 and low <= poc <= high < 105
    assert abs(sc.avwap(m, m.index[0]) - 101.5) < 1e-6 and abs(sc.avwap(m, m.index[1]) - 110.5) < 1e-6


def test_whole_card(tmp_path, capsys):
    rows, spy = bars(), bars(130, 400, 0.1)
    rows[-20][5] = 9e6  # 换手最多的一天 = 锚点
    (tmp_path / "x.json").write_text(json.dumps({"daily": rows, "m30": m30(rows), "spy": spy, "text": "ZZZT 截至"}))
    (tmp_path / "darkpool_trades").mkdir()
    assert sc.main(["zzzt", str(tmp_path / "x.json"), str(tmp_path), str(tmp_path / "o.png")]) == 0
    got = json.loads(capsys.readouterr().out)
    assert got["trend"] == "偏多" and got["anchor"] == rows[-20][0][:10] and got["rs20"] > 0
    assert (tmp_path / "o.png").stat().st_size > 30_000


def test_four_hour_direction():
    days = pd.bdate_range(end="2026-12-24", periods=20)
    def m(step):
        idx = pd.DatetimeIndex([d.tz_localize("America/New_York") + pd.Timedelta(hours=h) for d in days for h in (8, 10, 15)])
        c = [100.0 + step * i for i in range(len(idx))]
        return pd.DataFrame({"Open": c, "High": c, "Low": c, "Close": c, "Volume": 1.0}, index=idx)
    assert (sc.four_hour(m(1)), sc.four_hour(m(-1)), sc.four_hour(m(1).tail(9))) == ("偏多", "偏空", "数据不足")
    turn = m(1)
    turn.iloc[-1, 3] = 140.0  # 上升途中突然跌破：不硬说偏空
    assert sc.four_hour(turn) == "盘整"


def test_zones_need_more_than_one_reason():
    rows = bars(260, 100, 0)
    for i, r in enumerate(rows):
        r[2], r[3] = 101.0, 99.0
    for i in (-40, -20):
        rows[i][2] = 110.0  # 两次冲到同一高点
    rows[-30][3] = 90.0  # 只有一次的低点
    got = sc.zones(sc.daily(rows), 2.0, 99.5, None)
    up = [z for z in got if z["kind"] == "压力"]
    assert up[-1]["low"] == up[-1]["high"] == 110.0 and up[-1]["why"] == "前高×2" and all(z["low"] > 95 for z in got)
