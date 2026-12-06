from pathlib import Path

from quant_lab import auto_expand as ax


def test_next_batch_skips_existing(tmp_path, monkeypatch):
    (tmp_path / "AAA.csv").write_text("x")
    monkeypatch.setattr(ax, "ROOT", tmp_path)
    (tmp_path / "data").mkdir()
    (tmp_path / "data" / "universe_liquid.csv").write_text("代码,v\nAAA,3\nBBB,2\nCCC,1\nDDD,0\n")
    monkeypatch.setenv("T_ADD", "2")
    assert ax.next_batch(tmp_path, ["BBB"], "T_ADD") == ["CCC", "DDD"]
    monkeypatch.setenv("T_ADD", "0")
    assert ax.next_batch(tmp_path, [], "T_ADD") == []
