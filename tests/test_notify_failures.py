import importlib.util
from pathlib import Path

spec = importlib.util.spec_from_file_location("nf", Path(__file__).resolve().parents[1] / "scripts/notify_failures.py")
nf = importlib.util.module_from_spec(spec); spec.loader.exec_module(nf)


def test_message_dedupes_and_counts():
    m = nf.message("每日成交量监控", ["共振榜", "模型组合", "共振榜"], "https://x/run/1")
    assert "2 个步骤" in m and "共振榜、模型组合" in m and "https://x/run/1" in m


def test_no_failures_sends_nothing(tmp_path, monkeypatch):
    monkeypatch.setenv("RUNNER_TEMP", str(tmp_path))
    monkeypatch.delenv("DISCORD_WEBHOOK_URL", raising=False)
    assert nf.main() == 0
