from html.parser import HTMLParser
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


class PageParser(HTMLParser):
    def __init__(self):
        super().__init__()
        self.title = False
        self.module_scripts = 0
        self.links = []

    def handle_starttag(self, tag, attrs):
        values = dict(attrs)
        if tag == "title" and "管理中心" in values.get("",""):
            self.title = True
        if tag == "script" and values.get("type") == "module":
            self.module_scripts += 1
        if tag == "a":
            self.links.append(values.get("href", ""))


def test_smc_page_uses_real_sources_and_handles_missing_data():
    page = (ROOT / "docs/management.html").read_text(encoding="utf-8")
    parser = PageParser()
    parser.feed(page)
    assert parser.module_scripts == 1
    assert "data/prices_manifest.json" in page
    assert "docs/sixa.json" in page
    assert "data/forecast/spy_oos.csv" in page
    assert "H+1=21" in page
    assert "shared/research_lab/leaderboard.json" in page
    assert "/actions/runs?branch=main" in page
    assert "未接入" in page
    assert "不估算账单金额" in page


def test_existing_scorecard_links_to_management_center():
    index = (ROOT / "docs/index.html").read_text(encoding="utf-8")
    assert 'href="management.html"' in index
    assert "scorecard.json" in index
