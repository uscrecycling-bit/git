"""守住生产路径：共振榜 main() 能用到统一模型；跑正式结论的工作流装齐了依赖。"""
import re
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]


def test_main_uses_the_module_level_unified_model():
    pytest.importorskip("pandas_market_calendars")
    import resonance_board as rb

    # main() 里再 import 一次会让 um 变成局部变量，前面的使用就会 UnboundLocalError
    assert "um" not in rb.main.__code__.co_varnames and hasattr(rb.um, "expected_completed_session")


@pytest.mark.parametrize("script", ["resonance_board", "scorecard", "model_scorecard", "sixa_v2", "full_report", "daily_full_report"])
def test_workflows_install_the_exchange_calendar(script):
    for f in (ROOT / ".github/workflows").glob("*.yml"):
        s = f.read_text(encoding="utf-8")
        if re.search(rf"python (-m )?scripts[/.]{script}(\.py)?\b", s):
            assert "pandas_market_calendars" in s or "requirements.txt" in s, f"{f.name} 运行 {script} 但没装 pandas_market_calendars"
