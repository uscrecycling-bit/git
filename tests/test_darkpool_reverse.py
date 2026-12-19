import numpy as np
import pandas as pd

from quant_lab import darkpool_reverse as dpr
from quant_lab.darkpool_reverse import add_point_in_time_groups, cross_section_bins, evaluate_panel


def test_daily_quintiles_are_equal_count_and_stable_under_ties():
    panel = pd.DataFrame({"date": [pd.Timestamp("2020-01-02")] * 10,
                          "ticker": list("ABCDEFGHIJ"), "factor": [0.] * 10})
    bins = cross_section_bins(panel, "factor", 5)
    assert bins.astype(int).tolist() == [1, 1, 2, 2, 3, 3, 4, 4, 5, 5]


def test_event_returns_use_next_open_exit_open_cost_and_exit_cohort_split():
    sessions = pd.bdate_range("2020-01-01", periods=180)
    opens = pd.DataFrame({"AAA": np.arange(100., 280.), "BBB": np.arange(100., 280.)}, index=sessions)
    members = pd.DataFrame({"members": [frozenset({"AAA", "BBB"}), frozenset({"AAA", "BBB"})]},
                           index=pd.DatetimeIndex([sessions[0], sessions[-1]]))
    panel = pd.DataFrame({"date": [sessions[1], sessions[80]], "ticker": ["AAA", "BBB"],
                          "net_short_ratio": [.5, -.5], "quintile": [5, 1], "close": [101., 160.]})
    result = evaluate_panel(panel, opens, members, split=sessions[70])
    first = result.loc[result.date.eq(sessions[1])].iloc[0]
    assert first.entry == sessions[2]
    assert first.exit == sessions[62]
    expected = opens.at[sessions[62], "AAA"] / opens.at[sessions[2], "AAA"] * (1 - .001) ** 2 - 1
    assert np.isclose(first.long_net, expected)
    expected_short = 1 - opens.at[sessions[141], "BBB"] / opens.at[sessions[81], "BBB"] - .002
    second = result.loc[result.ticker.eq("BBB")].iloc[0]
    assert np.isclose(second.short_net, expected_short)
    assert first.phase == "发现期"  # actual exit session precedes the split


def test_market_cap_uses_only_shares_available_after_filing():
    sessions = pd.bdate_range("2020-01-01", periods=30)
    panel = pd.DataFrame({"date": [sessions[10], sessions[11], sessions[20]],
                          "ticker": ["AAA"] * 3, "close": [10., 11., 12.]})
    prices = {"Close": pd.DataFrame({"AAA": np.arange(10., 40.)}, index=sessions),
              "Volume": pd.DataFrame({"AAA": np.ones(30) * 1000}, index=sessions)}
    fundamentals = pd.DataFrame({"ticker": ["AAA"], "filed": [sessions[10]],
                                 "field": ["股数"], "value": [1_000_000.]})
    result, coverage = add_point_in_time_groups(panel, prices, fundamentals, sessions)
    assert pd.isna(result.loc[0, "mcap_proxy"])
    assert result.loc[1, "mcap_proxy"] == 11_000_000
    assert coverage["size_rows"] == 2


def test_quintile_nw_uses_daily_excess_not_absolute_net_return(monkeypatch):
    sessions = pd.bdate_range("2020-01-01", periods=35)
    group = pd.DataFrame({"date": sessions[:35], "long_net": .01,
                          "excess": -.02, "phase": "发现期"})
    captured = {}
    def fake_nw(values, lags):
        captured["values"] = values.copy()
        return -2.5
    monkeypatch.setattr(dpr, "newey_west_t", fake_nw)
    stats = dpr._daily_stats(group, sessions)
    assert stats["nw_t"] == -2.5
    assert np.allclose(captured["values"], -.02)


def test_reverse_portfolio_is_q1_long_q5_short_and_reports_gross_and_net():
    date = pd.Timestamp("2020-01-02")
    events = pd.DataFrame([
        {"date": date, "phase": "验证期", "quintile": 1, "ticker": "LOW",
         "long_net": .01796002, "long_gross": .02, "short_net": -.022,
         "short_gross": -.02, "excess": .01, "net_short_ratio": -.5},
        {"date": date, "phase": "验证期", "quintile": 5, "ticker": "HIGH",
         "long_net": -.012, "long_gross": -.01, "short_net": .008,
         "short_gross": .01, "excess": -.02, "net_short_ratio": .5},
    ])
    table = dpr.spread_table(events, pd.bdate_range("2020-01-01", periods=5), reverse=True)
    row = table.loc[table.phase.eq("验证期")].iloc[0]
    assert np.isclose(row.gross_mean, .03)
    assert np.isclose(row["mean"], .01796002 + .008)

