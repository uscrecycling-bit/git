from datetime import date

import pandas as pd
import pytest

from scripts import massive_daily as md


class R:
    def __init__(self, code=200, n=0):
        self.status_code, self.n = code, n

    def json(self):
        return {"results": [{"T": f"T{i:05d}", "o": 1, "h": 2, "l": 1, "c": 1.5, "v": 10, "vw": 1.4, "n": 3} for i in range(self.n)]}


@pytest.fixture(autouse=True)
def days(monkeypatch):
    monkeypatch.setattr(md, "trading_days", lambda t: ["2026-12-21", "2026-12-22", "2026-12-23"])


def test_newest_first_skips_saved_and_keeps_the_key_out(tmp_path, capsys):
    urls, naps = [], []

    def get(url, params, headers, timeout):
        assert "SECRET" not in url and "SECRET" not in str(params) and headers["Authorization"] == "Bearer SECRET"
        urls.append(url[-10:])
        return R(403) if url.endswith("23") else R(n=6000)
    assert md.run(tmp_path, "SECRET", date(2026, 12, 23), 9, get, naps.append) == 2
    assert urls == ["2026-12-23", "2026-12-22", "2026-12-21"] and min(naps) >= 12
    d = pd.read_csv(tmp_path / "massive/daily/2026/2026-12-22.csv.gz")
    assert len(d) == 6000 and list(d.columns) == list(md.COLS.values())
    urls.clear()
    assert md.run(tmp_path, "SECRET", date(2026, 12, 23), 9, get, naps.append) == 0 and urls == ["2026-12-23"]
    assert "SECRET" not in capsys.readouterr().out


def test_partial_day_is_not_saved_and_bad_key_stops(tmp_path):
    assert md.fetch("2026-12-22", "k", lambda *a, **k: R(n=100), lambda s: None) is None
    with pytest.raises(md.Stop):
        md.fetch("2026-12-22", "k", lambda *a, **k: R(401), lambda s: None)


def test_models_never_read_this_folder():
    """Massive 条款禁止训练模型：除采集程序外，代码里不能读 massive/。"""
    bad = [p for d in ("quant_lab", "scripts") for p in (md.ROOT / d).rglob("*.py")
           if p.name != "massive_daily.py" and any(x in p.read_text(encoding="utf-8") for x in ("massive/daily", "massive_daily", '"massive"'))]
    assert not bad
