import importlib.util
from pathlib import Path

spec = importlib.util.spec_from_file_location("alpaca_plan", Path(__file__).resolve().parents[1] / "scripts" / "alpaca_plan.py")
ap = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ap)


class R:
    def __init__(self, s):
        self.status_code = s


def test_classify():
    assert ap.classify(200) == "plus" and ap.classify(403) == "free" and ap.classify(500) == "free"


def test_detect_uses_status(monkeypatch):
    monkeypatch.setenv("APCA_API_KEY_ID", "x")
    monkeypatch.setenv("APCA_API_SECRET_KEY", "y")
    assert ap.detect(get=lambda *a, **k: R(200)) == "plus"
    assert ap.detect(get=lambda *a, **k: R(403)) == "free"

    def boom(*a, **k):
        raise OSError("offline")
    assert ap.detect(get=boom) == "free"


def test_detect_without_keys(monkeypatch):
    monkeypatch.delenv("APCA_API_KEY_ID", raising=False)
    monkeypatch.delenv("APCA_API_SECRET_KEY", raising=False)
    assert ap.detect(get=lambda *a, **k: R(200)) == "free"
