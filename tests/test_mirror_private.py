from scripts import mirror_private as mp


def test_copies_new_and_keeps_old_when_rows_drop(tmp_path):
    a, b = tmp_path / "a", tmp_path / "b"
    (a / "sub").mkdir(parents=True)
    b.mkdir()
    rows = "日期,v\n" + "".join(f"2026-01-{i:02d},1\n" for i in range(1, 31))
    (a / "GOOD.csv").write_text(rows + "2026-02-01,1\n")
    (b / "GOOD.csv").write_text(rows)
    (a / "BAD.csv").write_text("日期,v\n2026-02-01,1\n")
    (b / "BAD.csv").write_text(rows)
    (a / "sub/NEW.csv").write_text(rows)
    (a / "X.tmp").write_text("x")
    (b / "GONE.csv").write_text(rows)
    assert mp.copy(a, b) == (2, ["BAD.csv"])
    assert mp.last_date(b / "GOOD.csv") == "2026-02-01" and (b / "BAD.csv").read_text() == rows
    assert (b / "sub/NEW.csv").is_file() and (b / "GONE.csv").is_file() and not (b / "X.tmp").exists()
    assert mp.copy(a, b) == (0, ["BAD.csv"])


def test_catalog_counts_latest(tmp_path):
    k = tmp_path / "kline"
    k.mkdir()
    (k / "A.csv").write_text("日期,c\n2026-12-22,1\n")
    (k / "B.csv").write_text("日期,c\n2026-12-23,1\n")
    (k / "C.csv").write_text("日期,c\n")
    assert mp.catalog(tmp_path) == [["kline", 3, "2026-12-23", 1]]


def test_main_writes_catalog(tmp_path, monkeypatch):
    root, dst = tmp_path / "pub", tmp_path / "priv"
    (root / "data/flow").mkdir(parents=True)
    dst.mkdir()
    (root / "data/flow/NVDA.csv").write_text("日期,x\n2026-12-23,1\n")
    (root / "focus.txt").write_text("NVDA\n")
    monkeypatch.setattr(mp, "ROOT", root)
    assert mp.main([str(dst)]) == 0
    assert "flow,1,2026-12-23,1" in (dst / "目录.csv").read_text(encoding="utf-8") and (dst / "重点股.txt").is_file()
