import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import paper_scout as ps  # noqa: E402

XML = b"""<?xml version="1.0" encoding="UTF-8"?>
<feed xmlns="http://www.w3.org/2005/Atom">
<entry><id>http://arxiv.org/abs/2612.01234v2</id><published>2026-12-03T10:00:00Z</published>
<title>Momentum and Volatility Timing in US Equities</title>
<summary>We study cross-sectional momentum and volatility forecast with deflated Sharpe ratio to control backtest overfitting on CRSP stocks.</summary>
<author><name>A. Author</name></author><category term="q-fin.PM"/></entry>
<entry><id>http://arxiv.org/abs/2612.05678v1</id><published>2026-12-02T10:00:00Z</published>
<title>Bitcoin momentum</title><summary>Momentum in cryptocurrency markets.</summary>
<author><name>B. Author</name></author><category term="q-fin.TR"/></entry>
</feed>"""


def test_parse_and_score():
    papers = [ps.score(p) for p in ps.parse(XML)]
    assert papers[0]["arxiv_id"] == "2612.01234"
    assert papers[0]["相关分"] >= 4 and "动量" in papers[0]["主题"] and "防过拟合/检验" in papers[0]["主题"]
    assert papers[1]["相关分"] == 0  # 加密货币不相关


def test_render_has_codex_prompt():
    p = ps.score(ps.parse(XML)[0])
    md = ps.render([p], 2, "2026-12-05")
    assert "粘贴给 Codex" in md and "2612.01234" in md
    assert "本周没有" in ps.render([], 0, "2026-12-05")
