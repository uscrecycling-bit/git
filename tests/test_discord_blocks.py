import importlib.util
from pathlib import Path

import pytest

s = importlib.util.spec_from_file_location("db", Path(__file__).resolve().parents[1] / "scripts" / "discord_blocks.py")
db = importlib.util.module_from_spec(s)
s.loader.exec_module(db)
T = """# 大宗交易日报 2026-12-21
| 代码 | 大宗笔数 | 金额（百万$） | 占成交额 | 场外占比 | 大宗均价 | 全天 VWAP | 高于/低于 VWAP（百万$） |
|---|---:|---:|---:|---:|---:|---:|---|
| NVDA | 2 | 168 | 4.4% | 69% | 141.52 | 142.07 | 10 / 158 |

**NVDA**（全天 VWAP 142.07）

| 时间 | 价格 | 股数 | 金额（百万$） | 场所 | 相对 VWAP |
|---|---:|---:|---:|---|---|
| 11:00:11 | 143.00 | 70,000 | 10.0 | 交易所 | 上方 |
| 15:13:00 | 140.50 | 1,125,000 | 158.1 | 场外/暗池 | 下方 |
"""


def test_summary_and_largest_first():
    m = db.build(T)
    assert "2026-12-21" in m and "NVDA" in m and m.index("158.1") < m.index("10.0 百万") and "看不出买卖方向" in m and len(m) < 2000


def test_broken_report_is_not_sent():
    for bad in ("", "# 大宗交易日报 2026-12-21\n没有表"):
        with pytest.raises(ValueError):
            db.build(bad)


def test_default_is_print_only(monkeypatch, tmp_path, capsys):
    report = tmp_path / "report.md"
    report.write_text(T, encoding="utf-8")
    monkeypatch.setattr(db, "REPORT", report)
    monkeypatch.setenv("DISCORD_WEBHOOK_URL", "https://example.invalid/webhook")
    monkeypatch.setattr(db.urllib.request, "urlopen", lambda *a, **k: (_ for _ in ()).throw(AssertionError("不应发送")))
    assert db.main([]) == 0
    assert db.build(T) in capsys.readouterr().out
