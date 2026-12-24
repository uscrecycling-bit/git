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


def test_images_go_with_last_message(tmp_path, monkeypatch):
    img, sent = tmp_path / "2026-12-24_TSLA.png", []
    img.write_bytes(b"\x89PNG-data")

    class Ok:
        __enter__ = __exit__ = lambda self, *a: None

    monkeypatch.setattr(dm.urllib.request, "urlopen", lambda r, **k: sent.append(r) or Ok())
    monkeypatch.setenv("DISCORD_WEBHOOK_URL", "https://example.invalid/x")
    monkeypatch.setenv("MESSAGE", "长" * 3000)
    assert dm.main(["--send", str(img)]) == 0 and len(sent) == 2
    assert sent[0].get_header("Content-type") == "application/json" and b"PNG-data" not in sent[0].data
    assert sent[1].get_header("Content-type").startswith("multipart/form-data") and sent[1].data.count(b"PNG-data") == 1 and b"2026-12-24" not in sent[1].data
    monkeypatch.setenv("MESSAGE", "")  # 只发图
    assert dm.main(["--send", str(img)]) == 0 and len(sent) == 3
    assert dm.main(["--send"]) == 1 and len(sent) == 3
