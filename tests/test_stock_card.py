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


def test_anchored_price():
    m = frame([["2026-12-21 10:00:00-05:00", 0, 101.0, 100.0, 100.5, 900.0], ["2026-12-22 10:00:00-05:00", 0, 111.0, 110.0, 110.5, 100.0]])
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


def test_zones_drawn_like_by_hand():
    rows = bars(260, 100, 0)
    for r in rows:
        r[2], r[3] = 101.0, 99.0
    for i in (-40, -20):
        rows[i][2] = 110.0  # 两次冲到同一高点
    rows[-30][3], rows[-12][3] = 80.0, 90.0  # 80 = 60 天最低，一定画；90 只有一个理由，不画
    got = sc.zones(sc.daily(rows), 2.0, None)
    up = [z for z in got if z["kind"] == "压力"]
    assert up[-1]["high"] == 110.0 and up[-1]["start"] == sc.SHOW - 40 and [x[1:] for x in up[-1]["dots"]] == [(110.0, True)] * 2
    assert 110.0 - up[-1]["low"] <= 0.8 + 1e-9  # 从影线尖往下最多 0.4 倍 ATR
    assert any(z["low"] == 80.0 and "60 天最低" in z["why"] for z in got) and not any(z["low"] <= 90 <= z["high"] for z in got)


def test_waves_say_when_rules_are_broken():
    def path(*ends):
        c = [x for a, b in zip(ends, ends[1:]) for x in np.linspace(a, b, 21)[1:]]
        idx = pd.bdate_range(end="2026-12-24", periods=len(c) + 30)
        c = np.array([ends[0] + (i % 2) * 0.5 for i in range(30)] + c)
        return pd.DataFrame({"Open": c, "High": c + 0.5, "Low": c - 0.5, "Close": c, "Volume": 1e6}, index=idx)
    w = sc.waves(path(120, 100, 130, 115, 160, 145))  # 4 浪在 1 浪上面：没犯规
    assert w["ok"] and w["ends"][-1][2] == "4?" and "跌破 130 就是数错" in w["text"], w
    w = sc.waves(path(120, 100, 130, 115, 160, 118))  # 4 浪跌进 1 浪，3 浪又比 1 浪长：不是楔形
    assert not w["ok"] and "4 浪进了 1 浪，数不清" in w["text"], w
    w = sc.waves(path(120, 100, 150, 120, 160, 135))  # 一浪比一浪短：楔形例外
    assert not w["ok"] and "像楔形" in w["text"] and "跌破 130 就是数错" in w["text"], w
    w = sc.waves(path(120, 100, 140, 120, 150, 141.5, 160))  # 3 浪比 1 浪短：5 浪不能再比 3 浪长
    assert w["ok"] and "涨过 172 就是数错" in w["text"], w
    w = sc.waves(path(120, 100, 140, 120, 150, 141.5, 180))
    assert not w["ok"] and "3 浪最短" in w["text"], w
    w = sc.waves(path(120, 160, 130, 145, 100, 115))  # 下跌反过来
    assert w["ok"] and "涨过 130 就是数错" in w["text"], w


def test_candle_needs_place_and_volume():
    rows = bars(260, 100, 0)
    for i, x in enumerate(rows):
        x[1:5] = [100.0, 101.0, 99.0, 100.5 if i % 2 else 99.5]
    rows[-1][1:6] = [99.0, 106.0, 98.9, 105.5, 9e6]  # 支撑处放量长阳
    got = {x["name"]: x for x in sc.candles(sc.daily(rows))}
    assert got["放量长阳"]["bull"] and got["放量长阳"]["good"] and "十字星" not in got
