"""Run the preregistered six-masters and technical confirmation study.

Inputs are the versioned Alpaca price/fundamental Release assets, PIT S&P 500
membership history, and already collected feature/flow/macro data.  New signals
remain observation-only with zero formal votes.
"""
from __future__ import annotations

import argparse
import hashlib
import io
import inspect
import json
import sys
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from quant_lab import four_masters as fm  # noqa: E402

MEMBERS_URL = ("https://raw.githubusercontent.com/fja05680/sp500/master/"
               "S%26P%20500%20Historical%20Components%20%26%20Changes%20(Updated).csv")
PRICE_START = pd.Timestamp("2016-01-04")
MIN_COVERAGE = 0.95
STUDY_STRATEGIES = (
    *fm.MASTER_COLUMNS, "巴菲特质量", "大师3+", "大师3+-流动性-上升", "大师3+-流动性-下降",
    "大师3+-流动性-震荡", "大师4", "恐慌消退对照", "大师3+技术6+",
    "欧奈尔-M-确认上升", "欧奈尔-M-上升承压", "欧奈尔-M-调整中", "完整系统",
    "泰珀", "泰珀-信用确认", *(f"技术-{name}" for name in fm.TECH_COLUMNS),
    "技术共振-0-2", "技术共振-3-5", "技术共振-6-8",
    *(f"{etf}-流动性-{state}" for etf in ("SPY", "QQQ") for state in ("上升", "下降", "震荡")),
)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def source_sha256() -> str:
    digest = hashlib.sha256()
    for source in (ROOT / "quant_lab/four_masters.py", Path(__file__).resolve()):
        digest.update(source.name.encode("utf-8"))
        digest.update(source.read_bytes())
    return digest.hexdigest()


def event_rules_sha256() -> str:
    from quant_lab import four_masters as fm

    functions = (load_members, members_at, pit_field, load_panel, make_daily_rows,
                 fm.master_votes, fm.technical_signal_panels, fm.institution_wyckoff_row,
                 fm.liquidity_state, fm.tepper_credit_confirmation)
    digest = hashlib.sha256()
    for function in functions:
        digest.update(function.__qualname__.encode("utf-8"))
        digest.update(inspect.getsource(function).encode("utf-8"))
    for value in (PRICE_START, MIN_COVERAGE, fm.MASTER_COLUMNS, fm.TECH_COLUMNS, fm.HORIZONS):
        digest.update(repr(value).encode("utf-8"))
    return digest.hexdigest()


def load_members(cache: Path | None = None) -> pd.DataFrame:
    """Load PIT memberships; fail closed instead of falling back to current members."""
    if cache is not None and cache.is_file():
        raw = pd.read_csv(cache, parse_dates=["date"])
    else:
        import requests
        response = requests.get(MEMBERS_URL, timeout=60)
        response.raise_for_status()
        raw = pd.read_csv(io.StringIO(response.text), parse_dates=["date"])
        if cache is not None:
            cache.parent.mkdir(parents=True, exist_ok=True)
            raw.to_csv(cache, index=False)
    if not {"date", "tickers"}.issubset(raw.columns):
        raise ValueError("PIT membership file must contain date,tickers")
    raw = raw.dropna(subset=["date", "tickers"]).sort_values("date")
    raw["members"] = raw["tickers"].astype(str).str.replace(".", "-", regex=False).str.split(",").apply(frozenset)
    return raw[["date", "members"]].drop_duplicates("date", keep="last").set_index("date")


def members_at(members: pd.DataFrame, date: pd.Timestamp) -> frozenset[str]:
    pos = members.index.searchsorted(date, side="right") - 1
    return members["members"].iloc[pos] if pos >= 0 else frozenset()


def pit_field(fund: pd.DataFrame, field: str, sessions: pd.DatetimeIndex,
              tickers: list[str], max_age_days: int = 450) -> pd.DataFrame:
    """As-of filing values, available on the filing date and stale after 450 days."""
    out = pd.DataFrame(np.nan, index=sessions, columns=tickers, dtype=float)
    src = fund.loc[fund["field"].eq(field), ["ticker", "filed", "value"]].copy()
    src["filed"] = pd.to_datetime(src["filed"])
    for ticker, group in src.groupby("ticker", sort=False):
        if ticker not in out.columns:
            continue
        right = group.sort_values("filed").drop_duplicates("filed", keep="last")
        left = pd.DataFrame({"date": sessions})
        joined = pd.merge_asof(left, right.rename(columns={"filed": "date"}),
                               on="date", direction="backward",
                               tolerance=pd.Timedelta(days=max_age_days))
        out[ticker] = pd.to_numeric(joined["value"], errors="coerce").to_numpy()
    return out


def load_panel(path: Path) -> tuple[dict[str, pd.DataFrame], dict]:
    obj = pd.read_pickle(path)
    meta = obj.get("metadata", {})
    if meta.get("source") != "alpaca" or meta.get("feed") != "SIP":
        raise ValueError(f"必须使用版本化 Alpaca SIP 面板，实际来源={meta.get('source')}/{meta.get('feed')}")
    panel = obj["prices"]
    required = {"Open", "High", "Low", "Close", "RawClose", "Volume"}
    if required - set(panel):
        raise ValueError(f"价格面板缺列：{sorted(required - set(panel))}")
    for name, frame in panel.items():
        frame.index = pd.to_datetime(frame.index)
        frame.sort_index(inplace=True)
    return panel, meta


def make_daily_rows(panel: dict[str, pd.DataFrame], fund: pd.DataFrame,
                    members: pd.DataFrame, features_path: Path,
                    flow_path: Path, macro_path: Path,
                    max_sessions: int | None = None) -> tuple[pd.DataFrame, dict]:
    from scripts import resonance_board as rb

    close, raw_close, opens = panel["Close"], panel["RawClose"], panel["Open"]
    high, low, volume = panel["High"], panel["Low"], panel["Volume"]
    spy = close["SPY"].dropna()
    sessions = pd.DatetimeIndex(close.index[close.index >= PRICE_START])
    study_sessions = sessions[252:]
    if max_sessions is not None:
        study_sessions = study_sessions[:max_sessions]
    tickers = sorted(set().union(*(members_at(members, d) for d in sessions)))
    tickers = [t for t in tickers if t in close.columns and t not in {"SPY", "QQQ"}]
    technical, _ = fm.technical_signal_panels(panel)
    net_income = pit_field(fund, "净利润", pd.DatetimeIndex(close.index), tickers)
    shares_name = "稀释股数" if fund["field"].eq("稀释股数").any() else "股数"
    shares = pit_field(fund, shares_name, pd.DatetimeIndex(close.index), tickers)
    equity = pit_field(fund, "股东权益", pd.DatetimeIndex(close.index), tickers)
    assets = pit_field(fund, "总资产", pd.DatetimeIndex(close.index), tickers)
    debt = pit_field(fund, "有息负债", pd.DatetimeIndex(close.index), tickers)
    daily_beta = close[tickers].pct_change(fill_method=None).rolling(252, min_periods=121).cov(
        spy.pct_change(fill_method=None)
    ).div(spy.pct_change(fill_method=None).rolling(252, min_periods=121).var(), axis=0)
    earnings_yield = net_income.div(shares * raw_close[tickers].where(raw_close[tickers].gt(0)))
    roe = net_income.div(equity.where(equity.gt(0)))
    debt_ratio = debt.div(assets.where(assets.gt(0)))
    rs_raw = (0.4 * (close[tickers] / close[tickers].shift(63) - 1)
              + 0.2 * (close[tickers] / close[tickers].shift(126) - 1)
              + 0.2 * (close[tickers] / close[tickers].shift(189) - 1)
              + 0.2 * (close[tickers] / close[tickers].shift(252) - 1))
    template7 = technical["template7"][tickers]
    distance_high = technical["distance_high"][tickers]
    features = pd.read_parquet(features_path)
    features["date"] = pd.to_datetime(features["date"])
    features = features.set_index(["date", "ticker"])["恐惧贪婪"]
    fear_by_ticker = {ticker: group.droplevel("ticker").sort_index()
                      for ticker, group in features.groupby(level="ticker", sort=False)}
    flows = pd.read_parquet(flow_path)
    flows["date"] = pd.to_datetime(flows["date"])
    flows = flows.set_index(["date", "ticker"])
    histories = {
        ticker: pd.DataFrame({"Open": opens[ticker], "High": high[ticker], "Low": low[ticker],
                              "Close": close[ticker], "Volume": volume[ticker]}).dropna()
        for ticker in tickers
    }
    macro = pd.read_csv(macro_path)
    liquidity = fm.liquidity_state(pd.read_csv(ROOT / "data/macro/net_liquidity.csv"), sessions)
    fred = macro.set_index(pd.to_datetime(macro["日期"]))
    spread = pd.to_numeric(fred["高收益债利差"], errors="coerce").reindex(sessions).ffill().shift(1)
    credit_confirm = fm.tepper_credit_confirmation(spread)
    market_states = {}
    for date in sessions:
        p = close.index.get_loc(date)
        if p < 252:
            market_states[date] = "缺失"
        else:
            hist = pd.DataFrame({"Close": close["SPY"].iloc[:p + 1], "Volume": volume["SPY"].iloc[:p + 1]})
            market_states[date] = rb.market_status(hist.tail(260))["状态"]

    rows = []
    session_positions = {date: pos for pos, date in enumerate(close.index)}
    last_event: dict[tuple[str, str], int] = {}

    def emit(date: pd.Timestamp, ticker: str, universe: tuple[str, ...], strategy: str) -> None:
        key = (strategy, ticker)
        pos = session_positions[date]
        if key not in last_event or pos - last_event[key] >= 20:
            rows.append({"date": date, "ticker": ticker, "universe": universe, "strategy": strategy})
            last_event[key] = pos

    coverage = []
    for number, date in enumerate(study_sessions, 1):
        if number == 1 or number % 25 == 0:
            print(f"[信号重建] {number}/{len(study_sessions)} sessions，date={date.date()}，events={len(rows):,}",
                  flush=True)
        members_today = members_at(members, date)
        eligible = [t for t in members_today if t in close.columns and np.isfinite(close.at[date, t])]
        coverage.append(len(eligible) / len(members_today) if members_today else np.nan)
        if len(eligible) / max(len(members_today), 1) < MIN_COVERAGE:
            continue
        liq_state = liquidity.loc[date]
        if liq_state in {"上升", "下降", "震荡"}:
            for etf in ("SPY", "QQQ"):
                emit(date, etf, (etf,), f"{etf}-流动性-{liq_state}")
        yields = earnings_yield.loc[date, eligible]
        value_cut = yields.where(yields > 0).quantile(.80)
        debt_cut = debt_ratio.loc[date, eligible].where(debt_ratio.loc[date, eligible].ge(0)).median()
        rs = rs_raw.loc[date, eligible]
        rs_rating = (rs.rank(pct=True) * 99).round()
        record = []
        pos = close.index.get_loc(date)
        for ticker in eligible:
            hist = histories[ticker].loc[:date]
            if len(hist) < 253:
                continue
            try:
                price = fm.institution_wyckoff_row(hist)
            except (ValueError, FloatingPointError):
                continue
            if not price:
                continue
            for column in fm.TECH_COLUMNS:
                if column != "机构支撑阻力":
                    price[column] = int(technical[column].at[date, ticker])
            price["8指标多头数"] = sum(price[column] == 1 for column in fm.TECH_COLUMNS)
            price["date"], price["ticker"] = date, ticker
            price["RS评级"] = float(rs_rating.get(ticker, np.nan))
            price["价值前20"] = bool(pd.notna(yields.get(ticker)) and yields.get(ticker) > 0
                                    and pd.notna(value_cut) and yields.get(ticker) >= value_cut)
            price["beta"] = daily_beta.at[date, ticker]
            price["ROE"] = roe.at[date, ticker]
            price["负债资产比"] = debt_ratio.at[date, ticker]
            price["负债率中位数"] = debt_cut
            price["趋势模板"] = bool(template7.at[date, ticker] and price["RS评级"] >= 70)
            price["离52周高"] = distance_high.at[date, ticker]
            price["欧奈尔大盘状态"] = market_states[date]
            price["流动性状态"] = liquidity.loc[date]
            price["universe"] = tuple(eligible)
            fg = features.get((date, ticker), np.nan)
            flow = flows.loc[(date, ticker)] if (date, ticker) in flows.index else None
            if isinstance(flow, pd.DataFrame):
                flow = flow.iloc[-1]
            drop20 = close[ticker].iloc[pos] / close[ticker].iloc[pos - 20] - 1
            drop5 = close[ticker].iloc[pos] / close[ticker].iloc[pos - 5] - 1
            flow_ratio = (flow["大单净买"] / flow["成交额"]) if flow is not None and flow["成交额"] else np.nan
            price["恐慌吸筹"] = bool((drop20 <= -.15 or drop5 <= -.10) and pd.notna(fg)
                                      and fg <= 25 and pd.notna(flow_ratio) and flow_ratio > .005)
            fear_history = fear_by_ticker.get(ticker, pd.Series(dtype=float)).loc[:date].tail(10)
            fear_low = pd.to_numeric(fear_history, errors="coerce").min() if len(fear_history) else np.nan
            price["恐慌消退"] = bool(pd.notna(fg) and pd.notna(fear_low)
                                      and fear_low <= 25 and fg >= fear_low + 5)
            record.append(price)
        if not record:
            continue
        frame = pd.DataFrame(record).set_index("ticker")
        votes = fm.master_votes(frame)
        frame = frame.join(votes)
        day_universe = tuple(eligible)
        for _, row in frame.iterrows():
            ticker = str(row.name)
            for name in fm.MASTER_COLUMNS:
                if bool(row[name]):
                    emit(date, ticker, day_universe, name)
            if (bool(row["巴菲特"]) and pd.notna(row["ROE"]) and row["ROE"] > 0
                    and pd.notna(row["负债资产比"]) and row["负债资产比"] >= 0
                    and pd.notna(row["负债率中位数"]) and row["负债资产比"] <= row["负债率中位数"]):
                emit(date, ticker, day_universe, "巴菲特质量")
            if bool(row["大师3+"]):
                emit(date, ticker, day_universe, "大师3+")
                if row["流动性状态"] in {"上升", "下降", "震荡"}:
                    emit(date, ticker, day_universe, f"大师3+-流动性-{row['流动性状态']}")
            if bool(row["大师4"]):
                emit(date, ticker, day_universe, "大师4")
            if bool(row["恐慌消退"]):
                emit(date, ticker, day_universe, "恐慌消退对照")
            if bool(row["大师3+"]) and int(row["8指标多头数"]) >= 6:
                emit(date, ticker, day_universe, "大师3+技术6+")
            state = row["欧奈尔大盘状态"]
            if bool(row["欧奈尔"]) and state in {"确认上升", "上升承压", "调整中"}:
                emit(date, ticker, day_universe, f"欧奈尔-M-{state}")
            if bool(row["大师3+"]) and row["流动性状态"] != "缺失" and row["流动性状态"] != "下降" and state != "调整中":
                emit(date, ticker, day_universe, "完整系统")
            if bool(row["恐慌吸筹"]) and (bool(row["价值前20"]) or (pd.notna(row["beta"]) and row["beta"] < 1)) and row["流动性状态"] not in {"下降", "缺失"}:
                emit(date, ticker, day_universe, "泰珀")
                if bool(credit_confirm.loc[date]):
                    emit(date, ticker, day_universe, "泰珀-信用确认")
            for col in fm.TECH_COLUMNS:
                if row[col] == 1:
                    emit(date, ticker, day_universe, f"技术-{col}")
            ntech = int(row["8指标多头数"])
            bucket = "0-2" if ntech <= 2 else "3-5" if ntech <= 5 else "6-8"
            emit(date, ticker, day_universe, f"技术共振-{bucket}")
    result = pd.DataFrame(rows)
    return result, {"PIT覆盖率均值": float(np.nanmean(coverage)),
                    "PIT覆盖率最低": float(np.nanmin(coverage)),
                    "PIT覆盖检查日数": len(coverage),
                    "样本信号日": int(result["date"].nunique()) if not result.empty else 0,
                    "流动性数据起始": str(pd.to_datetime(pd.read_csv(ROOT / "data/macro/net_liquidity.csv")["日期"]).min().date()),
                    "恐惧贪婪起始": str(features.index.get_level_values("date").min().date()),
                    "资金起始": str(flows.index.get_level_values("date").min().date())}


def make_report(events: pd.DataFrame, opens: pd.DataFrame, metadata: dict, coverage: dict) -> str:
    if events.empty:
        raise ValueError("没有可评估事件；检查 PIT 成分覆盖、数据快照和信号窗口")
    sessions = pd.DatetimeIndex(opens.index)
    strategies = list(STUDY_STRATEGIES)
    output = ["# 六位大师与技术指标回测（任务 39）", "",
              f"- 价格：Alpaca SIP，{metadata.get('first_session')} 至 {metadata.get('last_session')}；"
              f"{coverage.get('价格股票数量')} 只，快照版本 {metadata.get('version')}。",
              f"- PIT 成分价格覆盖率：均值 {coverage['PIT覆盖率均值']:.1%}，最低 {coverage['PIT覆盖率最低']:.1%}；"
              f"低于 95% 的日期剔除。",
              f"- PIT 财报来自 SEC Release，按 filed as-of，净利润 stale >450 天不使用；"
              f"动量、β与技术指标只使用信号日及之前数据。",
              "- 巴菲特另列质量观察组：价值前20%且 β<1，再要求 filed-as-of ROE>0、"
              "有息负债/资产不高于当日 PIT 成分股中位数；不使用 Piotroski F 分数。",
              "- 成交：收盘信号、次日开盘入场；第 5/20/60 个交易日开盘退出；双边各 0.10%。",
              "- 20 交易日冷却按 ticker × strategy 执行；发现/验证按真实退出日切分，跨界事件剔除。",
              "- 所有新规则仍为观察、正式票数 0。事件序列 Sharpe / 最大回撤只是统计摘要，不能替代持仓约束下的组合回测。", "",
              "## 数据覆盖与限制", ""]
    for key, value in coverage.items():
        output.append(f"- {key}：{value}")
    output += ["- 净流动性每周值延后 7 日才可用；FRED 信用利差延后 1 个交易日；缺失状态不参与闸门。",
               "- SPY/QQQ 净流动性行报告 ETF 绝对收益；因同池只有自身，不展示同池超额、胜率或显著性。",
               "- 净流动性始于 2024-06，晚于预设发现/验证分界，因此德鲁肯米勒流动性分层及完整闸门组合没有发现期样本，不能作两期一致性判断。",
               "- 泰珀的逐股恐慌吸筹需要个股恐惧贪婪和大单资金；前者从 2023-11、资金从 2025-12 才覆盖，不能把更早缺失当作 False。",
               "- 恐惧贪婪/资金数据都晚于预设发现期；泰珀与恐慌消退对照缺少发现期样本，只能报告已覆盖阶段，不能据此晋级。",
               "", "## 结果", "",
               "| 规则 | 持有日 | 阶段 | 样本事件 | 平均收益 | 同池超额 | 超额胜率 | 事件序列最大回撤* | Sharpe* | 独立信号日 | NW t | p | DSR |",
              "|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    tested = []
    hypothesis_tests = len(strategies) * len(fm.HORIZONS) * 2
    for strategy in strategies:
        base_events = events.loc[events["strategy"].eq(strategy)].drop(columns="strategy")
        for horizon in fm.HORIZONS:
            frame = fm.event_returns(base_events, opens, horizon)
            for phase in ("发现期", "验证期"):
                part = frame.loc[frame["phase"].eq(phase)].sort_values(["date", "ticker"])
                stats = fm.summarize(part, horizon, n_trials=hypothesis_tests)
                if strategy.startswith(("SPY-流动性-", "QQQ-流动性-")):
                    # These are market-return rows, not alpha tests against the same ETF itself.
                    stats.update({"excess": np.nan, "win_rate": np.nan, "nw_t": np.nan,
                                  "p": np.nan, "dsr": np.nan})
                p = "—" if pd.isna(stats["p"]) else f"{stats['p']:.4g}"
                dsr = "—" if pd.isna(stats["dsr"]) else f"{stats['dsr']:.3f}"
                excess = "—" if pd.isna(stats["excess"]) else f"{stats['excess']:.2%}"
                win_rate = "—" if pd.isna(stats["win_rate"]) else f"{stats['win_rate']:.1%}"
                nw_t = "—" if pd.isna(stats["nw_t"]) else f"{stats['nw_t']:.2f}"
                output.append(f"| {strategy} | {horizon} | {phase} | {stats['n']} | {stats['asset_return']:.2%} | "
                              f"{excess} | {win_rate} | {stats['max_drawdown']:.2%} | "
                              f"{stats['sharpe']:.2f} | {stats['signal_days']} | {nw_t} | {p} | {dsr} |")
                tested.append({"strategy": strategy, "horizon": horizon, "phase": phase, **stats})
    output += ["", "## 等权队列组合对照", "",
               "比较四大师≥3、完整系统（≥3 × 流动性不下降 × 大盘不在调整中）及≥3+技术偏多≥6/8。"
               "每个有信号的交易日建立一个等权股票队列；每队使用初始净值的 (1−成本)/持有期，最多不超过 100% 毛敞口；"
               "收盘信号次日开盘买入、持有至第 H 个交易日开盘退出，买卖各收 0.10%，现金闲置不计收益。"
               "仅纳入退出日属于该阶段且全持有路径价格完整的事件；这是固定预算、无杠杆的比较组合，不代表正式仓位规则。", "",
               "| 组合规则 | 持有日 | 阶段 | 有效信号数 | 信号队列日 | 净值收益 | 最大回撤 | 年化 Sharpe | 持有日 |",
               "|---|---:|---|---:|---:|---:|---:|---:|---:|"]
    for strategy in ("大师3+", "完整系统", "大师3+技术6+"):
        strategy_events = events.loc[events["strategy"].eq(strategy)].drop(columns="strategy")
        for horizon in fm.HORIZONS:
            outcomes = fm.event_returns(strategy_events, opens, horizon)
            for phase in ("发现期", "验证期"):
                subset = outcomes.loc[outcomes["phase"].eq(phase)]
                keys = set(zip(subset["date"], subset["ticker"]))
                phase_events = strategy_events.loc[
                    [(pd.Timestamp(row.date), str(row.ticker)) in keys
                     for row in strategy_events.itertuples(index=False)]
                ]
                stats = fm.simulate_equal_weight_cohorts(phase_events, opens, horizon)
                def fmt(value, pattern):
                    return "—" if pd.isna(value) else format(value, pattern)
                output.append(f"| {strategy} | {horizon} | {phase} | {stats['signals']} | {stats['cohorts']} | "
                              f"{fmt(stats['return'], '.2%')} | {fmt(stats['max_drawdown'], '.2%')} | "
                              f"{fmt(stats['sharpe'], '.2f')} | {stats['holding_sessions']} |")
    output += ["", "组合表为描述性比较，不做额外显著性检验；未计滑点、税费、借券、容量及公司行动以外的执行限制。"]
    output += ["", f"- 多重检验次数：{hypothesis_tests}（{len(strategies)} 组 × 3 持有期 × 2 阶段）；"
               "DSR 基于信号日平均同池超额收益，试验数使用以上全部检验数。",
               "*注：最大回撤和 Sharpe 是逐笔事件按日期、代码排序后的诊断统计，不是并行持仓组合净值；"
               "要比较组合还需另行冻结仓位、现金和再平衡规则。NW t 先按信号日聚合超额，再按持有期−1 日滞后。"
               "DSR 也是事件级诊断；跨股票、跨信号日的持有期重叠未消除，不能解读为组合置信度。"
               "未达到验证期事件数≥30、发现/验证同向及验证 NW p<0.01 的策略，不得称为有效。"]
    passed = set()
    table = pd.DataFrame(tested)
    for (strategy, horizon), group in table.groupby(["strategy", "horizon"]):
        phases = group.set_index("phase")
        if {"发现期", "验证期"}.issubset(phases.index):
            a, b = phases.loc["发现期"], phases.loc["验证期"]
            if (b["n"] >= 30 and a["excess"] * b["excess"] > 0
                    and b["excess"] > 0 and b["p"] < .01):
                passed.add(strategy)
    output += ["", "## 留下 / 删除清单", "",
               f"- 暂列“保留观察、0 票”：{', '.join(sorted(passed)) if passed else '没有通过完整验证标准的规则'}。",
               f"- 其余规则：不进入评分；本报告不足以永久删除六大师原理，后续应先核实数据覆盖并在独立验证期复查。",
               "- 检验组合数：{}（大师、合计、技术单项/分档、闸门共 {} 组 × 3 持有期 × 2 阶段；未作多重检验校正）。".format(len(strategies), len(strategies)),
               "- NW p<0.01 是预注册门槛，未作 Holm 校正；DSR 用于补充控制多重试验偏差，所有规则依然 0 票。", ""]
    return "\n".join(output)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prices", type=Path, default=ROOT / "data_cache/prices_alpaca.pkl")
    parser.add_argument("--fundamentals", type=Path, default=ROOT / "data_cache/fundamentals_pit.parquet")
    parser.add_argument("--features", type=Path, default=ROOT / "data_cache/stock_features.parquet")
    parser.add_argument("--flow", type=Path, default=ROOT / "data_cache/flow_daily.parquet")
    parser.add_argument("--members", type=Path, default=ROOT / "data_cache/sp500_members.csv")
    parser.add_argument("--output", type=Path, default=ROOT / "backtests/四大师.md")
    parser.add_argument("--events-cache", type=Path, default=ROOT / "data_cache/four_masters_events.pkl")
    parser.add_argument("--reuse-events", action="store_true", help="reuse a hash-verified completed event rebuild")
    parser.add_argument("--max-sessions", type=int, help="smoke-test only; limits dates after the 252-session warm-up")
    args = parser.parse_args(argv)
    keys = []
    for key, path in (("alpaca", args.prices), ("fundamentals", args.fundamentals),
                      ("features", args.features), ("flow", args.flow)):
        if not path.is_file():
            keys.append(key)
    if keys:
        subprocess.run([sys.executable, str(ROOT / "scripts/fetch_price_cache.py"), *keys],
                       cwd=ROOT, check=True)
    for path in (args.prices, args.fundamentals, args.features, args.flow):
        if not path.is_file():
            raise SystemExit(f"缺少数据快照：{path}；Release 未提供所需资产")
    panel, metadata = load_panel(args.prices)
    fund = pd.read_parquet(args.fundamentals)
    if not {"ticker", "filed", "field", "value"}.issubset(fund):
        raise ValueError("SEC PIT 快照 schema 不符合 ticker,filed,field,value")
    members = load_members(args.members)
    snapshot_paths = (("价格 Alpaca", args.prices), ("SEC PIT 基本面", args.fundamentals),
                      ("恐惧贪婪特征", args.features), ("Alpaca 资金流", args.flow),
                      ("PIT 成分名单", args.members), ("FRED 宏观", ROOT / "data/macro/fred_long.csv"),
                      ("净流动性", ROOT / "data/macro/net_liquidity.csv"))
    code_hash = source_sha256()
    event_hash = event_rules_sha256()
    if args.reuse_events:
        cached = pd.read_pickle(args.events_cache)
        coverage = cached["coverage"]
        if coverage.get("事件规则 SHA-256") != event_hash:
            raise ValueError("事件缓存与当前研究代码不匹配；请重新运行完整回测")
        for label, path in snapshot_paths:
            if coverage.get(f"{label} SHA-256") != sha256(path):
                raise ValueError(f"事件缓存数据快照已变化：{label}；请重新运行完整回测")
        events = cached["events"]
    else:
        events, coverage = make_daily_rows(panel, fund, members, args.features, args.flow,
                                           ROOT / "data/macro/fred_long.csv", args.max_sessions)
    try:
        code_sha = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    except (OSError, subprocess.CalledProcessError):
        code_sha = "unknown"
    coverage["代码提交"] = code_sha
    for label, path in snapshot_paths:
        coverage[f"{label} SHA-256"] = sha256(path)
    coverage["研究代码 SHA-256"] = code_hash
    coverage["事件规则 SHA-256"] = event_hash
    coverage["价格股票数量"] = len(panel["Close"].columns)
    if not args.reuse_events:
        args.events_cache.parent.mkdir(parents=True, exist_ok=True)
        pd.to_pickle({"events": events, "coverage": coverage}, args.events_cache)
    report = make_report(events, panel["Open"], metadata, coverage)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(report, encoding="utf-8")
    print(f"报告写入 {args.output}；事件数={len(events):,}；coverage={coverage['PIT覆盖率均值']:.1%}")


if __name__ == "__main__":
    main()

