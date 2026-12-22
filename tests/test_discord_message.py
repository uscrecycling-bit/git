import importlib.util
from pathlib import Path

s = importlib.util.spec_from_file_location("dm", Path(__file__).resolve().parents[1] / "scripts" / "discord_message.py")
dm = importlib.util.module_from_spec(s)
s.loader.exec_module(dm)


def test_chunks_keep_all_text_and_respect_limit():
    t = "\n".join(f"第{i}行" + "字" * 90 for i in range(60)) + "\n" + "长" * 4000
    c = dm.chunks(t)
    assert all(0 < len(x) <= dm.LIMIT for x in c) and "".join(c).replace("\n", "") == t.replace("\n", "")
    assert dm.chunks("a\\nb") == ["a\nb"] and dm.chunks("  ") == []


def test_default_is_print_only(monkeypatch, capsys):
    monkeypatch.setenv("MESSAGE", "你好")
    monkeypatch.setattr(dm.urllib.request, "urlopen", lambda *a, **k: (_ for _ in ()).throw(AssertionError("不应发送")))
    assert dm.main([]) == 0 and "你好" in capsys.readouterr().out
