import numpy as np
import pandas as pd

from quant_lab import alpaca_options as ao


def test_implied_vol_roundtrip():
    for call in (True, False):
        p = ao.bs_price(100, 105, 30 / 365, 0.45, call)
        assert abs(ao.implied_vol(p, 100, 105, 30 / 365, call) - 0.45) < 1e-4
    assert np.isnan(ao.implied_vol(0.0, 100, 100, 0.1, True))


def test_daily_features_pc_iv_skew():
    day = pd.Timestamp("2025-01-02")
    exp = day + pd.Timedelta(days=30)
    S, T, sig = 100.0, 30 / 365, 0.5
    chain = pd.DataFrame([
        {"symbol": "C100", "type": "call", "strike": 100.0, "expiration": exp},
        {"symbol": "P100", "type": "put", "strike": 100.0, "expiration": exp},
        {"symbol": "P90", "type": "put", "strike": 90.0, "expiration": exp},
        {"symbol": "C110", "type": "call", "strike": 110.0, "expiration": exp},
        {"symbol": "FAR", "type": "put", "strike": 50.0, "expiration": exp},
    ])
    px = {"C100": ao.bs_price(S, 100, T, sig, True), "P100": ao.bs_price(S, 100, T, sig, False),
          "P90": ao.bs_price(S, 90, T, 0.6, False), "C110": ao.bs_price(S, 110, T, 0.45, True), "FAR": 0.05}
    vol = {"C100": 1000, "P100": 500, "P90": 300, "C110": 200, "FAR": 9999}
    bars = pd.DataFrame([{"symbol": k, "date": day, "close": v, "volume": vol[k], "vwap": v} for k, v in px.items()])
    f = ao.daily_features(chain, bars, pd.Series({day: S}))
    r = f.loc[day]
    assert r["看涨成交"] == 1200 and r["看跌成交"] == 800  # 远虚值 FAR 不计入
    assert abs(r["ATM_IV"] - 0.5) < 1e-3
    assert abs(r["偏度"] - 0.15) < 1e-3


def test_flag_unusual_volume_vs_oi():
    day = pd.Timestamp("2025-01-02")
    exp = day + pd.Timedelta(days=10)
    chain = pd.DataFrame([
        {"symbol": "A", "type": "call", "strike": 110.0, "expiration": exp, "oi": 200},     # 新开仓：量 5000 ≫ 仓 200
        {"symbol": "B", "type": "call", "strike": 100.0, "expiration": exp, "oi": 50000},   # 量大但仓更大：不算异常
        {"symbol": "C", "type": "put", "strike": 90.0, "expiration": exp, "oi": 100},       # 金额太小
    ])
    bars = pd.DataFrame([
        {"symbol": "A", "date": day, "close": 2.0, "volume": 5000, "vwap": 2.0},
        {"symbol": "B", "date": day, "close": 5.0, "volume": 8000, "vwap": 5.0},
        {"symbol": "C", "date": day, "close": 0.05, "volume": 3000, "vwap": 0.05},
    ])
    hit = ao.flag_unusual(bars, chain, 100.0)
    assert list(hit["symbol"]) == ["A"]
    assert abs(hit["虚实"].iloc[0] - 0.10) < 1e-9 and hit["金额"].iloc[0] == 1_000_000


def test_flag_unusual_skips_expiring_contracts():
    day = pd.Timestamp("2025-01-02")
    chain = pd.DataFrame([{"symbol": "Z", "type": "call", "strike": 100.0, "expiration": day, "oi": 10}])
    bars = pd.DataFrame([{"symbol": "Z", "date": day, "close": 1.0, "volume": 90000, "vwap": 1.0}])
    assert ao.flag_unusual(bars, chain, 100.0).empty


def test_option_requests_clamp_both_dates_and_deduplicate(monkeypatch):
    calls = []
    monkeypatch.setattr(ao.ad, "_default_end", lambda: pd.Timestamp("2024-02-02T21:00Z"))

    def paged(url, params, key, session):
        calls.append(params)
        sym = params["symbols"]
        bar = {"t": "2024-02-02T05:00Z", "c": 3, "v": 10}
        yield {sym: [bar]}
        yield {sym: [bar]}

    monkeypatch.setattr(ao.ad, "_paged", paged)
    ordinary = "TSLA240315C00200000"
    adjusted = "1TSLA240501P00187500"
    out = ao.option_bars([ordinary, adjusted, ordinary], "2024-01-01", "2024-02-03")
    assert out["symbol"].tolist() == [ordinary] and len(calls) == 1
    assert calls[0]["start"] == "2024-02-01T05:00:00Z"
    assert calls[0]["end"] == "2024-02-02T21:00:00Z"
    assert ao.option_bars([ordinary], "2024-02-04", None).empty
    assert ao.option_bars([adjusted], "2024-02-01", "2024-02-02").empty
    assert len(calls) == 1


def test_expired_contracts_paginate_and_paper_auth_uses_live(monkeypatch):
    import json
    import requests

    seen = []

    def get(url, params, session):
        seen.append((url, params.copy()))
        if "paper-api" in url:
            resp = requests.Response()
            resp.status_code = 403
            resp._content = json.dumps({"message": "Forbidden"}).encode()
            raise requests.HTTPError(response=resp)
        if params["status"] == "active":
            return {"option_contracts": []}
        row = {"symbol": "B" if params.get("page_token") else "A", "expiration_date": "2024-03-15",
               "type": "call", "strike_price": "100"}
        return {"option_contracts": [row], "next_page_token": None if row["symbol"] == "B" else "next"}

    monkeypatch.setattr(ao.ad, "_get", get)
    data = ao.contracts("TSLA", "2024-03-01", "2024-03-31")
    assert data["symbol"].tolist() == ["A", "B"]
    assert seen[-1][1]["page_token"] == "next"


def test_daily_features_rejects_beyond_45d_and_empty_filter():
    day = pd.Timestamp("2025-01-02")
    chain = pd.DataFrame([{"symbol": "FAR", "type": "put", "strike": 100., "expiration": day + pd.Timedelta(days=46)}])
    bars = pd.DataFrame([{"symbol": "FAR", "date": day, "close": 4., "volume": 100., "vwap": 4.}])
    assert ao.daily_features(chain, bars, pd.Series({day: 100.})).empty


def test_merge_keeps_existing_days_missing_from_refresh():
    from scripts.options_hist import merge_history

    old = pd.DataFrame({"x": [1, 2, 3]}, index=pd.to_datetime(["2024-02-01", "2024-02-02", "2024-02-05"]))
    new = pd.DataFrame({"x": [4]}, index=old.index[1:2])
    assert merge_history(old, new)["x"].tolist() == [1, 4, 3]


def test_daily_features_handles_empty_catalog_concat():
    """GEV 等新上市股票：早期月份合约目录为空，拼接后到期日曾变成 object，导致 TypeError。"""
    import pandas as pd
    from quant_lab import alpaca_options as ao
    empty = pd.DataFrame(columns=ao.CHAIN_COLUMNS)
    real = pd.DataFrame({"symbol": ["GEV240419C00150000"], "type": ["call"], "strike": [150.0],
                         "expiration": pd.to_datetime(["2024-04-19"]), "oi": [1.0], "oi_date": ["2024-04-01"]})
    chain = pd.concat([empty, real], ignore_index=True)
    bars = pd.DataFrame({"symbol": ["GEV240419C00150000"], "date": pd.to_datetime(["2024-04-03"]),
                         "close": [5.0], "volume": [10], "vwap": [5.0]})
    out = ao.daily_features(chain, bars, pd.Series([150.0], index=pd.to_datetime(["2024-04-03"])))
    assert len(out) == 1 and out["看涨成交"].iloc[0] == 10


def test_underlying_bars_uses_existing_class_share_convention(monkeypatch):
    seen = []
    def bars(symbols, start, end, adjustment):
        seen.extend(symbols)
        return {symbols[0]: pd.DataFrame({"Close": [100]})}
    monkeypatch.setattr(ao.ad, "bars", bars)
    symbol, raw = ao._underlying_bars("BRK-B", "2024-02-01", "2024-02-03")
    assert symbol == "BRK.B" and "BRK.B" in raw
    assert ao._underlying_bars("ATH-PRE", "2024-02-01", "2024-02-03")[0] == "ATH-PRE"
    assert seen == ["BRK.B", "ATH-PRE"]


def test_underlying_bars_rejects_only_explicit_symbol_error(monkeypatch):
    import json
    import pytest
    import requests

    def respond(status, message):
        def bars(*args, **kwargs):
            response = requests.Response()
            response.status_code = status
            response._content = json.dumps({"message": message}).encode()
            raise requests.HTTPError(response=response)
        monkeypatch.setattr(ao.ad, "bars", bars)

    for message in ("invalid symbol: F-PRC", "symbol ATH-PRE is invalid"):
        respond(400, message)
        with pytest.raises(ao.UnderlyingSymbolRejected, match="HTTP 400"):
            ao._underlying_bars("F-PRC", "2024-02-01", "2024-02-03")
    for status, message in [(400, "invalid start date"), (403, "invalid symbol"),
                            (429, "rate limit"), (500, "internal error")]:
        respond(status, message)
        with pytest.raises(RuntimeError, match=f"HTTP {status}") as exc:
            ao._underlying_bars("F-PRC", "2024-02-01", "2024-02-03")
        assert not isinstance(exc.value, ao.UnderlyingSymbolRejected)


def test_optional_rejected_symbol_preserves_history_and_required_fails(tmp_path, monkeypatch):
    from scripts import options_hist as hist

    monkeypatch.setattr(hist, "ROOT", tmp_path)
    monkeypatch.setattr(hist, "OUT", tmp_path / "data" / "options_hist")
    (tmp_path / "shared").mkdir()
    hist.OUT.mkdir(parents=True)
    archive = hist.OUT / "F-PRC.csv"
    original = ",PC成交,ATM_IV\n2024-02-01,1,0.2\n"
    archive.write_text(original, encoding="utf-8")
    def history(symbol, *args, **kwargs):
        if symbol == "F-PRC":
            raise ao.UnderlyingSymbolRejected("HTTP 400 [invalid symbol]")
        return pd.DataFrame({"PC成交": [1.1], "ATM_IV": [0.3]}, index=pd.to_datetime(["2024-02-02"]))
    monkeypatch.setattr(ao, "history", history)
    assert hist.main(["F-PRC", "SPY"], optional={"F-PRC"}) == 0
    assert archive.read_text(encoding="utf-8") == original
    assert (hist.OUT / "SPY.csv").is_file()
    report = (tmp_path / "shared" / "期权历史.md").read_text(encoding="utf-8")
    assert "可选标的代码被明确拒绝 1" in report and "覆盖缺口" in report
    assert hist.main(["F-PRC"]) == 1


def test_temporary_error_is_not_optional_or_permanent(tmp_path, monkeypatch):
    from scripts import options_hist as hist

    monkeypatch.setattr(hist, "ROOT", tmp_path)
    monkeypatch.setattr(hist, "OUT", tmp_path / "data" / "options_hist")
    monkeypatch.setattr(hist, "AUTO_ADDED", {"ZZZ"})
    (tmp_path / "shared").mkdir()
    def fail(*args, **kwargs):
        raise RuntimeError("HTTP 429")
    monkeypatch.setattr(ao, "history", fail)
    assert hist.main(["ZZZ"], optional={"ZZZ"}) == 1
    assert not (hist.OUT / "_自动扩充失败.txt").exists()
