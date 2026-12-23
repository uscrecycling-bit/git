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


def test_weekday_writes_one_small_file_per_day_and_weekend_refreshes_all(tmp_path, monkeypatch):
    from datetime import datetime as real

    root, dst = tmp_path / "pub", tmp_path / "priv"
    k = root / "data/kline"
    k.mkdir(parents=True)
    (dst / "kline").mkdir(parents=True)
    (root / "focus.txt").write_text("A\n")
    old = "日期,Close\n2026-12-01,1\n2026-12-22,2\n"
    (dst / "kline/A.csv").write_text(old)
    (k / "A.csv").write_text(old + "2026-12-23,3\n")
    (k / "NEW.csv").write_text("日期,Close\n2026-12-23,9\n")
    monkeypatch.setattr(mp, "ROOT", root)

    def on(day):
        class Clock(real):
            @classmethod
            def now(cls, tz=None):
                return real.fromisoformat(day + "T20:00:00")
        monkeypatch.setattr(mp, "datetime", Clock)
        assert mp.main([str(dst)]) == 0

    on("2026-12-23")                                                   # 周三
    assert (dst / "kline/A.csv").read_text() == old and (dst / "kline/NEW.csv").is_file()
    assert (dst / "daily/kline/2026-12-23.csv").read_text() == "代码,日期,Close\nA,2026-12-23,3\nNEW,2026-12-23,9\n"
    assert not (dst / "daily/kline/2026-12-01.csv").exists()
    on("2026-12-26")                                                   # 周六
    assert (dst / "kline/A.csv").read_text().endswith("2026-12-23,3\n")
