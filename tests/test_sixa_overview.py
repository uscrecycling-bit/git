from scripts import sixa_overview


def test_compact_overview_distinguishes_estimates_observations_and_confirmed_scores():
    cutoff = "2026-12-04"
    snap = {"schema_version": "2.0", "last_allowed_close": cutoff, "generated_at": cutoff,
            "market": {"probabilities": {"as_of": cutoff, "horizon_sessions": 20,
                                        "up": .59, "not_up": .41, "down_over_5pct": .12},
                       "as_of": cutoff, "breadth": {"站上200日比例": .55},
                       "dix": {"as_of": cutoff, "ratio": .41},
                       "fear_greed_v3": {"as_of": "2026-12-07", "score": 99},
                       "official_calendar": {"CPI": {"date": "2026-12-10"}}},
            "instruments": {"SPY": {"price": 728, "price_as_of": cutoff,
                                   "key_levels": {"support": [{"price": 720}], "resistance": [{"price": 738}]}},
                            "AAPL": {"formal_score": {"net_votes": 2}, "dimensions": {
                                "EA": {"metrics": {"Finnhub 下次财报": {"days_to_earnings": 2}}}}}}}
    old = {"日期": "2026-12-05", "ETF预警": {"预警": True}}
    text = sixa_overview.render(snap, old)
    assert 1 <= len(text.splitlines()) <= 13
    assert "上涨 59%" in text and "未上涨 41%" in text and "跌超5% 12%" in text
    assert "价值评分 1 只" in text and "DIX 41%" in text and "大盘恐贪 缺" in text
    assert "CPI 12-10" in text and "AAPL 2天后财报" in text
    assert "SPY 720.00/738.00" in text and "ETF预警 缺" in text
    assert "99" not in text


def test_missing_snapshot_is_clear():
    assert "统一快照暂缺" in sixa_overview.render({}, {})
