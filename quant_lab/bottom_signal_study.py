"""Rebuild and evaluate resonance-board bottom signals from point-in-time daily bars."""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

from quant_lab.backtest_utils import newey_west_t, split_cohorts

HORIZONS = (5, 20, 60)
SPLIT = pd.Timestamp("2021-01-04")
ONE_WAY_COST = 0.001


def rebuild_daily_events(prices: dict, members: pd.DataFrame, flow: pd.DataFrame,
                         *, start: str = "2016-01-04", end: str | None = None) -> tuple[pd.DataFrame, dict]:
    """Re-run the production bottom_check causally on every eligible daily PIT bar.

    Flow is converted to the production 5-session large-order net-buy/turnover ratio.
    Stock sentiment is calculated from the repository's price-only fear/greed v3
    recipe, timestamp by timestamp; today's precomputed ``latest.csv`` is never used.
    """
    from quant_lab import fear_greed as fg

    price_sessions = pd.DatetimeIndex(prices["Close"].index)
    sessions = price_sessions[(price_sessions >= pd.Timestamp(start)) &
                               (price_sessions <= pd.Timestamp(end) if end else True)]
    if not len(sessions):
        return pd.DataFrame(), {"sessions": 0, "excluded_after_members_snapshot": 0}
    if len(members):
        sessions = sessions[sessions <= members.index.max()]
    close = prices["Close"].reindex(sessions)
    spy = close["SPY"] if "SPY" in close else pd.Series(dtype=float)
    # Preserve exactly the current function's accepted market inputs.
    flow = flow.copy()
    flow["date"] = pd.to_datetime(flow["date"]).dt.normalize()
    flow["ticker"] = flow["ticker"].astype(str).str.upper()
    flow["ratio"] = pd.to_numeric(flow["大单净买"], errors="coerce") / pd.to_numeric(flow["成交额"], errors="coerce").replace(0, np.nan)
    flow = flow.sort_values("date").groupby("ticker", sort=False)
    flow_by_ticker = {}
    for ticker, part in flow:
        part = part.drop_duplicates("date", keep="last").set_index("date")
        # Production ``money`` sums raw amounts over the latest five rows, not daily ratios.
        numerator = pd.to_numeric(part["大单净买"], errors="coerce").rolling(5, min_periods=5).sum()
        denominator = pd.to_numeric(part["成交额"], errors="coerce").rolling(5, min_periods=5).sum()
        flow_by_ticker[ticker] = (numerator / denominator.replace(0, np.nan)).reindex(sessions)

    rows, audit = [], {"sessions": len(sessions), "checked_bars": 0,
                       "missing_flow_bars": 0, "missing_sentiment_bars": 0,
                       "invalid_price_bars": 0,
                       "excluded_after_members_snapshot": 0,
                       "signal_counts": {"✅": 0, "🟡": 0}}
    last_member_date = members.index.max()
    audit["excluded_after_members_snapshot"] = int((price_sessions > last_member_date).sum())
    first_pos = int(sessions.searchsorted(members.index.min(), side="left")) if len(members) else len(sessions)
    roster_cache = {d: members_at(members, d) for d in sessions[first_pos:] if d <= last_member_date}
    universe = set().union(*(set(x) for x in members.members)) if len(members) else set()
    # Symbol-wise computation keeps every indicator causal: each call sees bars through t only.
    for ticker in close.columns:
        if ticker == "SPY" or ticker not in universe:
            continue
        series = {k: prices[k][ticker].reindex(sessions) for k in ("Open", "High", "Low", "Close", "Volume")
                  if k in prices and ticker in prices[k].columns}
        if len(series) != 5:
            continue
        bars = pd.DataFrame(series)
        valid = bars[["Open", "High", "Low", "Close", "Volume"]].notna().all(axis=1) & \
                bars[["Open", "High", "Low", "Close"]].gt(0).all(axis=1) & bars["Volume"].ge(0)
        audit["invalid_price_bars"] += int((~valid).sum())
        bars = bars.loc[valid]
        if len(bars) < 80:
            continue
        # The stock fear/greed score uses price inputs only. Every rank is lagged by the
        # shared calculator, so a score at t cannot use future observations.
        bench = spy.reindex(bars.index)
        sentiment = fg.score(fg.components(bars, benchmark=bench))
        money = flow_by_ticker.get(ticker, pd.Series(index=sessions, dtype=float)).reindex(bars.index)
        signals = daily_bottom_rule(bars, money, sentiment)
        audit["checked_bars"] += sum(1 for d in bars.index[79:] if ticker in roster_cache.get(d, ()))
        audit["missing_flow_bars"] += sum(1 for d in bars.index[79:] if ticker in roster_cache.get(d, ()) and
                                           not np.isfinite(money.get(d, np.nan)))
        audit["missing_sentiment_bars"] += sum(1 for d in bars.index[79:] if ticker in roster_cache.get(d, ()) and
                                                not np.isfinite(sentiment.get(d, np.nan)))
        for date, signal in signals.iterrows():
            if date not in roster_cache:
                continue
            if ticker not in roster_cache.get(date, ()):
                continue
            label = str(signal.label)
            rows.append({"date": date, "ticker": ticker, "label": label,
                         "tech_score": int(signal.tech_score), "fund_flow": signal.money,
                         "sentiment": signal.sentiment, "signal_score": int(signal.signal_score)})
            audit["signal_counts"][label] += 1
    events = pd.DataFrame(rows)
    if events.empty:
        return events, audit
    # A contiguous bottom episode per ticker/label contributes its first session only.
    events = events.sort_values(["ticker", "label", "date"], kind="stable")
    event_rows = []
    for _, group in events.groupby(["ticker", "label"], sort=False):
        last = None
        for idx, row in group.iterrows():
            pos = sessions.get_loc(row.date)
            if last is None or pos - last >= 20:
                event_rows.append(idx)
                last = pos

    events = events.loc[event_rows].reset_index(drop=True)
    audit["first_event_after_20_session_cooldown"] = len(events)
    return events.reset_index(drop=True), audit


def members_at(history: pd.DataFrame, date: pd.Timestamp) -> frozenset[str]:
    date = pd.Timestamp(date)
    if not len(history) or date > history.index.max():
        return frozenset()
    pos = history.index.searchsorted(date, side="right") - 1
    return history["members"].iloc[pos] if pos >= 0 else frozenset()


def load_members(path: Path) -> pd.DataFrame:
    raw = pd.read_csv(path, parse_dates=["date"])
    if not {"date", "tickers"}.issubset(raw.columns):
        raise ValueError("PIT membership file must contain date,tickers")
    raw = raw.dropna(subset=["date", "tickers"]).sort_values("date")
    raw["members"] = raw["tickers"].astype(str).str.replace(".", "-", regex=False).str.split(",").apply(frozenset)
    return raw[["date", "members"]].drop_duplicates("date", keep="last").set_index("date")


def bottom_zone_mask(bars: pd.DataFrame) -> pd.Series:
    """Use the production resonance-board stage rule for every historical date."""
    from scripts.resonance_board import stage

    c = bars["Close"]
    dd = c / bars["High"].rolling(60, min_periods=60).max() - 1
    stages = stage(bars, history=True)
    return (dd.le(-0.10) | stages.isin(["①筑底", "④下跌"])).fillna(False)


def daily_bottom_rule(bars: pd.DataFrame, money: pd.Series, sentiment: pd.Series) -> pd.DataFrame:
    """Vectorized equivalent of bottom_check, returning only ✅/🟡 daily labels."""
    c, h, l, v = (bars[k].astype(float) for k in ("Close", "High", "Low", "Volume"))
    m20 = c.rolling(20).mean()
    stop_fall = l.rolling(5).min() > l.shift(5).rolling(15).min()
    above_20 = c > m20
    delta = c.diff()
    rsi = 100 - 100 / (1 + delta.clip(lower=0).ewm(alpha=1 / 14).mean() /
                       (-delta.clip(upper=0)).ewm(alpha=1 / 14).mean())
    prev35_close_min = c.rolling(35).min().shift(5)
    prev35_rsi_min = rsi.rolling(35).min().shift(5)
    bottom_div = (c <= c.rolling(20).min()) & (c < prev35_close_min) & (rsi > prev35_rsi_min + 2)
    rsi_turn = (rsi.rolling(20).min() <= 35) & (rsi >= 45) | bottom_div
    macd = c.ewm(span=12).mean() - c.ewm(span=26).mean()
    hist = macd - macd.ewm(span=9).mean()
    macd_turn = (hist > 0) & (hist.shift(1) <= 0) | hist.diff().gt(0).rolling(3).min().gt(0)
    vm50 = v.rolling(50).mean()
    panic_day = (c.diff() < 0) & (v >= 2 * vm50)
    prior_low60 = l.shift(1).rolling(60).min()
    vol_up = v >= 1.3 * vm50
    spring = (l < prior_low60) & (c > prior_low60) & vol_up
    panic = panic_day.astype(float).rolling(20).max().fillna(0).gt(0) | spring

    # VWAP since the first occurrence of the lowest low in the trailing 60 sessions.
    tpv = ((h + l + c) / 3 * v).to_numpy(dtype=float)
    vol = v.to_numpy(dtype=float)
    lows = l.to_numpy(dtype=float)
    avwap = np.full(len(bars), np.nan)
    if len(bars) >= 60:
        tpw = np.lib.stride_tricks.sliding_window_view(tpv, 60)
        vw = np.lib.stride_tricks.sliding_window_view(vol, 60)
        lw = np.lib.stride_tricks.sliding_window_view(lows, 60)
        anchor = lw.argmin(axis=1)
        tp_cum, v_cum = np.cumsum(tpw, axis=1), np.cumsum(vw, axis=1)
        row = np.arange(len(anchor))
        before_tp = np.where(anchor > 0, tp_cum[row, np.maximum(anchor - 1, 0)], 0.)
        before_v = np.where(anchor > 0, v_cum[row, np.maximum(anchor - 1, 0)], 0.)
        den = v_cum[:, -1] - before_v
        avwap[59:] = np.divide(tp_cum[:, -1] - before_tp, den,
                               out=np.full(len(den), np.nan), where=den > 0)
    above_cost = c.to_numpy(dtype=float) > avwap
    tech = (stop_fall.fillna(False).to_numpy(dtype=bool).astype(int) +
            above_20.fillna(False).to_numpy(dtype=bool).astype(int) +
            rsi_turn.fillna(False).to_numpy(dtype=bool).astype(int) +
            macd_turn.fillna(False).to_numpy(dtype=bool).astype(int) +
            panic.fillna(False).to_numpy(dtype=bool).astype(int) + above_cost.astype(int))
    mf = pd.to_numeric(money.reindex(bars.index), errors="coerce").to_numpy(dtype=float)
    sen = pd.to_numeric(sentiment.reindex(bars.index), errors="coerce").to_numpy(dtype=float)
    # Production mood(sd) is 1 only when the 10-session trough <=25 has rebounded >=5.
    low10 = pd.Series(sen, index=bars.index).rolling(10, min_periods=1).min().to_numpy()
    mood_up = np.isfinite(sen) & np.isfinite(low10) & (low10 <= 25) & (sen >= low10 + 5)
    mon = np.isfinite(mf) & (mf > 0.005)
    labels = np.full(len(bars), "", dtype=object)
    zone = bottom_zone_mask(bars).to_numpy(dtype=bool)
    eligible = np.arange(len(bars)) >= 79
    buy = eligible & zone & (tech >= 4) & above_20.fillna(False).to_numpy(dtype=bool) & mon & mood_up
    probe = eligible & zone & (tech >= 4) & (mon | mood_up) & ~buy
    labels[buy], labels[probe] = "✅", "🟡"
    return pd.DataFrame({"label": labels, "tech_score": tech, "money": mf, "sentiment": sen,
                         "signal_score": tech + mon.astype(int) + mood_up.astype(int)}, index=bars.index).loc[lambda x: x.label.ne("")]


def archived_events(signals: pd.DataFrame, members: pd.DataFrame, *,
                    sessions: pd.DatetimeIndex, cooldown_sessions: int = 20) -> tuple[pd.DataFrame, dict]:
    """Map strength 60/50 to ✅/🟡 and retain only the first event per ticker/label/cooldown."""
    required = {"日期", "代码", "强度"}
    if required - set(signals.columns):
        raise ValueError(f"signal archive missing columns: {sorted(required - set(signals.columns))}")
    x = signals.loc[:, ["日期", "代码", "强度"]].copy()
    x["date"] = pd.to_datetime(x.pop("日期")).dt.normalize()
    x["ticker"] = x.pop("代码").astype(str).str.upper()
    strength = pd.to_numeric(x.pop("强度"), errors="coerce")
    x["label"] = strength.map({60: "✅", 50: "🟡"})
    x = x.dropna(subset=["label"]).sort_values(["ticker", "label", "date"], kind="stable")
    archive_label_counts = x.groupby("label").size().to_dict()
    archive_dates = int(x.date.nunique())
    in_pit = np.fromiter((str(row.ticker) in members_at(members, row.date) for row in x.itertuples()),
                         dtype=bool, count=len(x))
    x["in_pit"] = in_pit
    candidates = x.loc[x.in_pit].copy().reset_index(drop=True)
    sessions = pd.DatetimeIndex(sessions)
    last: dict[tuple[str, str], int] = {}
    keep = []
    for i, row in candidates.iterrows():
        key = (row.ticker, row.label)
        pos = int(sessions.searchsorted(row.date, side="left"))
        if pos >= len(sessions) or sessions[pos] != row.date:
            continue
        if key not in last or pos - last[key] >= cooldown_sessions:
            keep.append(i)
            last[key] = pos
    dropped = {"archive_rows": int(len(signals)), "valid_labels": int(len(x)),
               "archive_dates": archive_dates, "archive_label_counts": archive_label_counts,
               "pit_events_before_cooldown": int(len(candidates)),
               "pit_events_after_cooldown": int(len(keep)),
               "excluded_non_pit": int((~x.in_pit).sum()),
               "excluded_after_members_snapshot": int(x.date.gt(members.index.max()).sum()),
               "label_counts": candidates.groupby("label").size().to_dict()}
    return candidates.loc[keep].reset_index(drop=True), dropped


def event_returns(events: pd.DataFrame, opens: pd.DataFrame, members: pd.DataFrame,
                  *, horizons: tuple[int, ...] = HORIZONS, split: pd.Timestamp = SPLIT,
                  cost: float = ONE_WAY_COST) -> tuple[pd.DataFrame, dict]:
    sessions, columns = pd.DatetimeIndex(opens.index), pd.Index(opens.columns)
    price = opens.to_numpy(dtype=float, copy=False)
    rows, coverage = [], {}
    for horizon in horizons:
        possible, pending, pending_signal_date, no_price, straddlers = {}, {}, {}, {}, {}
        local = events.copy()
        local["si"] = sessions.get_indexer(pd.to_datetime(local["date"]))
        local["ti"] = columns.get_indexer(local["ticker"].astype(str))
        for event in local.itertuples(index=False):
            if event.si < 0:
                label = str(event.label)
                if pd.Timestamp(event.date) > sessions[-1]:
                    pending_signal_date[label] = pending_signal_date.get(label, 0) + 1
                else:
                    no_price[label] = no_price.get(label, 0) + 1
                continue
            if event.ti < 0:
                no_price[str(event.label)] = no_price.get(str(event.label), 0) + 1
                continue
            label = str(event.label)
            entry_i, exit_i = event.si + 1, event.si + horizon + 1
            if exit_i >= len(sessions):
                pending[label] = pending.get(label, 0) + 1
                continue
            disc, val = split_cohorts(pd.DatetimeIndex([pd.Timestamp(event.date)]), None, split,
                                      sessions=sessions, holding_sessions=horizon)
            phase = "发现期" if disc[0] else "验证期" if val[0] else "跨界"
            if phase == "跨界":
                straddlers[label] = straddlers.get(label, 0) + 1
                continue
            possible[(label, phase)] = possible.get((label, phase), 0) + 1
            entry_px, exit_px = price[entry_i, event.ti], price[exit_i, event.ti]
            if not np.isfinite(entry_px) or not np.isfinite(exit_px) or min(entry_px, exit_px) <= 0:
                no_price[(label, phase)] = no_price.get((label, phase), 0) + 1
                continue
            ret = exit_px / entry_px * (1 - cost) ** 2 - 1
            roster = members_at(members, pd.Timestamp(event.date))
            inds = columns.get_indexer(list(roster))
            inds = inds[inds >= 0]
            a, b = price[entry_i, inds], price[exit_i, inds]
            valid = np.isfinite(a) & np.isfinite(b) & (a > 0) & (b > 0)
            if not valid.any():
                no_price[(label, phase)] = no_price.get((label, phase), 0) + 1
                continue
            benchmark = float(np.mean(b[valid] / a[valid] * (1 - cost) ** 2 - 1))
            rows.append({"date": pd.Timestamp(event.date), "ticker": event.ticker, "label": event.label,
                         "horizon": horizon, "asset_return": ret, "benchmark": benchmark,
                         "excess": ret - benchmark, "entry": sessions[entry_i], "exit": sessions[exit_i]})
        coverage[horizon] = {label: {"possible_pit_events": possible.get((label, "发现期"), 0) + possible.get((label, "验证期"), 0),
                                     "possible_by_phase": {phase: possible.get((label, phase), 0) for phase in ("发现期", "验证期")},
                                     "pending_exit": pending.get(label, 0),
                                     "pending_signal_date": pending_signal_date.get(label, 0),
                                     "missing_price": sum(no_price.get((label, phase), 0) for phase in ("发现期", "验证期")),
                                     "straddler": straddlers.get(label, 0)}
                             for label in ("✅", "🟡")}
    result = pd.DataFrame(rows)
    if result.empty:
        return result, coverage
    result["phase"] = "跨界/不可用"
    for horizon, group in result.groupby("horizon"):
        discovery, validation = split_cohorts(pd.DatetimeIndex(group["date"]), None, split,
                                               sessions=sessions, holding_sessions=int(horizon))
        result.loc[group.index, "phase"] = np.select([discovery, validation], ["发现期", "验证期"],
                                                       default="跨界/不可用")
    result = result.loc[result.phase.ne("跨界/不可用")].reset_index(drop=True)
    return result, coverage


def summarize(group: pd.DataFrame, sessions: pd.DatetimeIndex) -> dict:
    if group.empty:
        return {"n": 0, "days": 0, "mean": np.nan, "win": np.nan, "excess": np.nan,
                "excess_win": np.nan, "nw_t": np.nan, "p": np.nan}
    daily = group.groupby("date", sort=True)["excess"].mean()
    calendar = sessions[(sessions >= daily.index.min()) & (sessions <= daily.index.max())]
    daily = daily.reindex(calendar, fill_value=0.)
    t = newey_west_t(daily, lags=max(1, int(group.horizon.iloc[0]))) if len(daily) >= 30 else np.nan
    return {"n": len(group), "days": int(group.date.nunique()), "mean": float(group.asset_return.mean()),
            "win": float(group.asset_return.gt(0).mean()), "excess": float(group.excess.mean()),
            "excess_win": float(group.excess.gt(0).mean()), "nw_t": t,
            "p": math.erfc(abs(t) / math.sqrt(2)) if np.isfinite(t) else np.nan}


def master_bottom_baseline(path: Path) -> dict[str, dict]:
    raw = json.loads(path.read_text(encoding="utf-8"))
    return {key: value for key, value in raw.items() if "|大师+底部|" in key}


def render(events: pd.DataFrame, results: pd.DataFrame, coverage: dict, audit: dict,
           sessions: pd.DatetimeIndex, baseline: dict[str, dict], snapshot_sha: str,
           member_last: pd.Timestamp) -> str:
    lines = ["# 共振榜底部判断事件回测（任务 31）", "",
             "**结论：底部 ✅/🟡 目前不足以判断，信号观察、0 票。** 现有档案只有 5 个信号日，事件高度同日相关；只有最早日能结算 5 日结果，20/60 日尚未成熟，不能进行有效的发现/样本外比较。", "",
             "## 冻结规则与口径", "",
             "- 来源为既有 `data/signals/底部买入.csv`：强度 60 映射原评分器 ✅，强度 50 映射 🟡；不从今日状态倒推历史。每只股票/标签 20 个交易日冷却，仅保留首个事件。",
             "- 只纳入信号日 PIT 标普成分；PIT 快照截至最后日期后不外推。收盘信号 → 次日开盘入场 → 第 5/20/60 个后续开盘退出；双边各扣 0.10%。基准是信号日 PIT 标普池同期开盘等权，超额=股票净收益−基准净收益。",
             "- 发现/验证按计划退出日使用 `backtest_utils.split_cohorts(sessions=...)`；跨界剔除。Newey–West t 按信号日组合均值、滞后为持有期；少于 30 个有效信号日不计算显著性。", "",
             "## 信号档案与成熟情况", "",
             f"- 文件 SHA-256：`{snapshot_sha}`；原档案 {audit['archive_rows']} 行，{audit['valid_labels']} 行可映射 ✅/🟡，覆盖 {audit['archive_dates']} 个日期；标签计数 {audit['archive_label_counts']}。",
             f"- PIT 成分快照截至 {member_last:%Y-%m-%d}；原档案中 {audit['excluded_after_members_snapshot']} 行信号晚于该快照，不能验证其 S&P 成分身份。保守剔除后 {audit['pit_events_before_cooldown']} 条，20 日冷却后 {audit['pit_events_after_cooldown']} 条。", "",
             f"- Alpaca SIP 价格快照截至 {sessions.max():%Y-%m-%d}；原始信号中最早的 12-04 批次有机会形成 5 日描述值，但 12-10 之后尚未成熟；所有日期都晚于 PIT 成分快照，不能计入正式样本。", "",
             "| 标签 | 期限 | 阶段 | PIT 可回测事件 | 未到期 | 缺价 | 有效事件 | 信号日 | 均值收益 | 胜率 | 超额均值 | 超额胜率 | NW-t | p |",
             "|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    labels = ("✅", "🟡")
    for label in labels:
        for horizon in HORIZONS:
            cv = coverage.get(horizon, {})
            group = results.loc[results.label.eq(label) & results.horizon.eq(horizon)] if not results.empty else pd.DataFrame()
            for phase in ("发现期", "验证期"):
                part = group.loc[group.phase.eq(phase)] if not group.empty else group
                s = summarize(part, sessions)
                label_cov = cv.get(label, {})
                pending = label_cov.get("pending_exit", 0) + label_cov.get("pending_signal_date", 0)
                possible = label_cov.get("possible_by_phase", {}).get(phase, 0)
                if s["n"] < 30 or s["days"] < 30:
                    vals = ["不足以判断"] * 7
                else:
                    vals = [f"{s['mean']:+.2%}", f"{s['win']:.1%}", f"{s['excess']:+.2%}",
                            f"{s['excess_win']:.1%}", f"{s['nw_t']:.2f}", f"{s['p']:.4g}", ""]
                lines.append(f"| {label} | {horizon} | {phase} | {possible} | {pending} | {label_cov.get('missing_price', 0)} | {s['n']} | {s['days']} | "
                             f"{vals[0]} | {vals[1]} | {vals[2]} | {vals[3]} | {vals[4]} | {vals[5]} |")
    lines += ["", "## PR #76「大师 + 底部」历史对照", "",
              "下面是仓库 `data/masters/回测.json` 已保存的 PR #76 结果，按其原始月度批次和原始发现/验证定义照录；1 个月近似 20 交易日、3 个月近似 60 日。它不是本次每日 ✅/🟡 事件研究的公平对照，不能把两组差异解释成底部信号的增量效果。", "",
              "| 大师规则 | 持有(月) | 发现批次 | 发现超额/批 | 发现 p | 验证批次 | 验证超额/批 | 验证 p | 原结论 |",
              "|---|---:|---:|---:|---:|---:|---:|---:|---|"]
    for key in sorted(baseline):
        d = baseline[key]
        d1, v1 = d.get("发现期", {}), d.get("验证期", {})
        lines.append(f"| {d.get('大师', key.split('|')[0])} | {d.get('H')} | {d1.get('批数', 0)} | {d1.get('超额每期', float('nan')):+.2%} | {d1.get('p', float('nan')):.4g} | "
                     f"{v1.get('批数', 0)} | {v1.get('超额每期', float('nan')):+.2%} | {v1.get('p', float('nan')):.4g} | {d.get('结论', '')} |")
    lines += ["", "## 判读限制", "",
              f"- {audit['archive_rows']} 条原始记录分布在 {audit['archive_dates']} 个近端交易日；它们不能当作独立样本。同一天的股票回报共受市场冲击，且唯一已成熟日期最多只有一个横截面日期。该日的横截面描述值不报告为显著性证据。",
              "- 20/60 日的最新入场尚未到计划退出日；不得提前结算或删去未成熟样本。所有成熟事件都落在验证期，发现期为零，样本外方向一致性无法检查。",
              "- 当前信号档案不保存完整 8 项原始条件及分数明细；ETF/非 PIT 标的被排除。无法从单日 `signal_matrix` 安全重建更早信号。",
              "- PR #76 的“大师 + 底部”已有历史数据，但该规则构造、月度再平衡、标的池与本次底部✅/🟡触发不同，只作上下文参照。", "",
              "状态：继续观察，正式 0 票；等积累跨多个不同市场时期的完整逐日信号归档后再做正式检验。", "",
              "以上是历史统计研究，不构成投资建议。"]
    return "\n".join(lines) + "\n"


