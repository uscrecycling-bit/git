"""Publish the shared 6A snapshot; legacy reports are rendered from the same data."""
from __future__ import annotations

import argparse
import os
import re
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from quant_lab import alpaca_data, economic_calendar, finnhub, news_features, sector_rotation, signals, sixa
from quant_lab.data import load_fred
from quant_lab.unified_model import current_result, expected_completed_session, load_formal_results
from quant_lab.v3 import DataCenterAdapter, run_all_domains

CORE = ("SPY", "QQQ", "AAPL", "MSFT", "GOOGL", "AMZN", "META", "NVDA", "TSLA")
OUT = ROOT / "docs/sixa.json"


def default_tickers(root: Path = ROOT) -> list[str]:
    """Core set plus all focus and daily watchlist symbols, without duplicates."""
    values = list(CORE)
    for filename in ("focus.txt", "watchlist.txt"):
        path = root / filename
        if path.is_file():
            values.extend(line.strip().upper().replace(".", "-") for line in path.read_text(encoding="utf-8").splitlines()
                          if line.strip() and not line.lstrip().startswith("#"))
    return list(dict.fromkeys(values))
ARCHIVE = ROOT / "backtests/results"


def market_tape(day, tickers):
    from quant_lab import pro_model

    os.environ["PRICE_SOURCE"] = "alpaca"
    start = (pd.Timestamp(day) - pd.Timedelta(days=900)).date().isoformat()
    panel = pro_model.download_prices(list(dict.fromkeys([*tickers, *sector_rotation.SECTORS])), start)
    return {key: frame.sort_index().loc[:pd.Timestamp(day)] for key, frame in panel.items()}


def isolated(errors, label, calculate, default):
    try:
        return calculate()
    except Exception as exc:
        errors[label] = type(exc).__name__
        return default


def intraday_flow(tickers, now):
    from scripts.volume_report import intraday_flow_batch

    result = {"source": "Alpaca SIP 5Min volume proxy", "checked_at": now,
              "status": "missing", "rows": {}}
    try:
        raw = intraday_flow_batch(tickers)
    except Exception as exc:
        return {**result, "reason": type(exc).__name__}
    for ticker, frame in raw.items():
        if frame.empty:
            continue
        last = frame.iloc[-1]
        seen = last["行情时间"]
        if seen.date() != now.date() or seen > now or min(now, last["观察窗收盘"]) - seen > pd.Timedelta(minutes=35):
            continue
        result["rows"][ticker] = {"status": "observation", "as_of": seen, "partial_session": seen < last["观察窗收盘"],
                                  "turnover_usd": last["全天成交额"], "large_bar_net_usd": last["大单净流入"],
                                  "large_bar_net_share": last["大单净流入占比"], "all_bar_net_usd": last["全部净流入"]}
    result["status"] = "observation" if result["rows"] else "missing"
    return result


def market_context(day):
    state = sixa.dated_json(ROOT / "data/w3data/latest.json", "日期", day, 7)
    market = {"as_of": state.get("日期"), "source": "data/w3data/latest.json", "status": "observation" if state else "missing",
              "breadth": state.get("广度"), "resonance": state.get("共振"), "etf_risk": state.get("ETF预警")}
    path = ROOT / "data/macro/vol_family.csv"
    if path.is_file():
        frame = pd.read_csv(path).dropna(subset=["DATE", "VIX"]).sort_values("DATE")
        frame = frame.loc[frame["DATE"].map(lambda d: bool(sixa.current_day(d, day, 7)))]
        if len(frame):
            row = frame.iloc[-1]
            ratio = row["VIX"] / row["VIX3M"] if row["VIX3M"] > 0 else None
            market["volatility"] = {"as_of": row["DATE"], "source": "Cboe/data/macro/vol_family.csv",
                                    "vix": row["VIX"], "vix_3m": row["VIX3M"], "vix_ratio": ratio,
                                    "vvix": row["VVIX"], "skew": row["SKEW"]}
    return market, state


def credit_context(day):
    start = pd.Timestamp(day) - pd.Timedelta(days=60)
    spread = load_fred("BAA10Y", start.strftime("%Y-%m-%d")).dropna().sort_index().loc[
        lambda s: s.index < pd.Timestamp(day)]
    if spread.empty or not sixa.current_day(spread.index[-1], day, 7):
        return None
    return {"status": "observation", "source": "FRED BAA10Y", "as_of": spread.index[-1].date(),
            "spread_pct": spread.iloc[-1], "change_20_observations_pp": spread.diff(20).iloc[-1]}


def kline_today(history):
    """今天出现的蜡烛图形态 + 尼森语境（位置、量）。只作观察，零票；历史表现见 shared/K线形态.md。"""
    import kline_patterns as kp
    p, cx = kp.patterns(history), kp.context(history)
    names = [n for n in p.columns[p.iloc[-1].to_numpy()] if n != "十字星"] + (["十字星"] if p["十字星"].iloc[-1] else [])
    if not names:
        return None
    last = cx.iloc[-1]
    return {"形态": names, "位置": "在支撑" if last["近支撑"] else "在阻力" if last["近阻力"] else "半空中",
            "量": "放量" if last["放量"] else "缩量", "说明": "单根形态回测无效，需位置+放量+次日确认"}


def v3_bundle_status(bundle, domain_results, target_day):
    """Mark the published V3 bundle current only when its kline is current and no input/evidence is future dated."""
    target = pd.Timestamp(target_day).date()
    if not domain_results:
        return "unavailable"
    kline = bundle.get("kline")
    if kline is None or not kline.as_of or pd.Timestamp(kline.as_of).date() != target:
        return "stale"

    def not_future(value):
        if value in (None, ""):
            return True
        try:
            return pd.Timestamp(str(value)[:10]).date() <= target
        except (TypeError, ValueError):
            return False

    if any(snap.as_of and not not_future(snap.as_of) for snap in bundle.snapshots.values()):
        return "stale"
    for result in domain_results.values():
        item = result.to_dict() if hasattr(result, "to_dict") else result
        if not_future(item.get("signal_time")) is False:
            return "stale"
        for evidence in item.get("evidence", []):
            evidence = evidence.to_dict() if hasattr(evidence, "to_dict") else evidence
            if not_future(evidence.get("as_of")) is False:
                return "stale"
    return "current"


def make_snapshot(tickers, now, live=True, archive_recommendation=False):
    from scripts import sixa_report as blocks

    day = pd.Timestamp(expected_completed_session(now)).date()
    errors = {}
    tape = isolated(errors, "daily_prices", lambda: market_tape(day, tickers), {}) if live else {}
    market, state = isolated(errors, "macro", lambda: market_context(day), ({}, {}))
    market["credit"] = isolated(errors, "credit", lambda: credit_context(day), None) if live else None
    official = isolated(errors, "official_calendar", lambda: economic_calendar.upcoming(now), {}) if live else {}
    market["official_calendar"] = official
    client = finnhub.Client() if live else None
    if client is not None and not client.token:
        errors["finnhub"] = "missing_api_key"
    recommendations, earnings_estimates = {}, {}
    v3_adapter = DataCenterAdapter(root=ROOT)
    dix_metrics = sixa.dated_json(ROOT / "data/dix/latest.json", "as_of", day, 7)
    market["dix"] = dix_metrics or {"status": "missing"}
    fear = sixa.dated_json(ROOT / "data/fear_greed/market_v3.json", "as_of", day, 7)
    market["fear_greed_v3"] = fear or {"status": "missing"}
    stock_fear = ROOT / "data/fear_greed/latest.csv"
    fear_rows = {}
    if stock_fear.is_file():
        data = isolated(errors, "fear_greed_v3", lambda: pd.read_csv(stock_fear), pd.DataFrame())
        if {"代码", "日期", "分数", "v2对照"}.issubset(data.columns):
            data = data[data["日期"].map(lambda d: sixa.current_day(d, day, 7) is not None).astype(bool)]
            fear_rows = data.sort_values("日期").drop_duplicates("代码", keep="last").set_index("代码").to_dict("index")

    card = sixa.dated_json(ROOT / "docs/scorecard.json", "data_date", day, 10)
    cards = {r["ticker"]: r for r in card.get("rows", [])}
    news = isolated(errors, "news", lambda: news_features.panels(
        news_features.load(), pd.DatetimeIndex([pd.Timestamp(day)]), tickers), {})
    fundamental = ARCHIVE / "fundamental_z.csv.gz"
    fa = isolated(errors, "fundamentals", lambda: pd.read_csv(fundamental, index_col=[0, 1], parse_dates=[0]), None) if fundamental.is_file() else None
    ml_scores, ml_calibration = ARCHIVE / "ml_v3_scores.csv.gz", ARCHIVE / "calibration.csv"
    ml = isolated(errors, "frozen_ml_archive", lambda: (
        pd.read_csv(ml_scores, index_col=0, parse_dates=True), pd.read_csv(ml_calibration)), None
    ) if ml_scores.is_file() and ml_calibration.is_file() else None
    registered = isolated(errors, "formal_signals", signals.load_all, pd.DataFrame(columns=signals.COLS))
    formal = sixa.approved_votes(registered, state, day)
    results = {}
    sqm_results = isolated(errors, "sqm_result", lambda: load_formal_results(ROOT / "data/resonance_board.csv"), {})
    flow = intraday_flow(tickers, now) if live else {"source": "Alpaca SIP 5Min volume proxy", "status": "not_requested", "rows": {}}
    for ticker in tickers:
        marks, issues = [], {}
        item = cards.get(ticker, {})
        ta, levels = {}, {}
        ta_date = card.get("data_date") if item else None
        ta_source = "docs/scorecard.json (legacy Yahoo-derived snapshot)" if item else None
        if item:
            ta = {"收盘": item.get("price"), "日涨跌": item.get("chg1d"), "20日实际波动(%)": item.get("rv20")}
            levels = {"support": [{"price": item["sup"], "basis": item.get("sup_src")}] if item.get("sup") else [],
                      "resistance": [{"price": item["res"], "basis": item.get("res_src")}] if item.get("res") else [],
                      "touch_10d_random_walk": {k: item[k] / 100 for k in ("p_sup10", "p_res10", "p_res_first") if item.get(k) is not None}}
        if ticker in tape.get("Close", ()):
            history = pd.DataFrame({k: tape[k][ticker] for k in ("Open", "High", "Low", "Close", "Volume")}).dropna()
            if len(history) >= 60:
                info, series = isolated(issues, "TA", lambda: blocks.ta_block(ticker, marks, history), ({}, None))
                if series is not None:
                    ta, ta_date, ta_source = info, series.index[-1].date(), "Alpaca SIP / tech_report"
                    candle = isolated(issues, "K线形态", lambda: kline_today(history), None)
                    if candle:
                        ta["K线形态（观察）"] = candle
                    lv = isolated(issues, "levels", lambda: blocks.levels_block(ticker, series, marks), {})
                    if lv:
                        levels = {key: [{"price": price, "basis": basis} for price, basis in lv[zh]]
                                  for key, zh in (("support", "支撑"), ("resistance", "阻力"))}
        ma = isolated(issues, "MA", lambda: blocks.ma_block(ticker, marks, item, day), {})
        if ticker in ("SPY", "QQQ") and dix_metrics:
            ma["DIX 场外卖空代理"] = dix_metrics
        sa = isolated(issues, "SA", lambda: blocks.sa_block(ticker, marks, item, day, state, news), {})
        if ticker in fear_rows:
            data = fear_rows[ticker]
            sa["恐惧贪婪 v3"] = {"as_of": data["日期"], "score": data["分数"], "v2": data["v2对照"]}
        if ticker in ("SPY", "QQQ") and fear:
            sa["大盘恐惧贪婪 v3"] = fear
        fa_metrics = isolated(issues, "FA", lambda: blocks.fa_block(ticker, marks, item, day, fa), {})
        company = live and ticker not in ("SPY", "QQQ")
        provider_enabled = bool(company and client.token)
        ea = isolated(issues, "EA", lambda: blocks.ea_block(
            ticker, marks, include_calendar=not provider_enabled), {}) if company else {}
        if official:
            ea["美国官方日程"] = official
        recommendation, beats, earning = None, None, None
        if provider_enabled:
            observed_day = now.date()
            earning = isolated(issues, "finnhub_earnings_calendar",
                               lambda: client.next_earnings(ticker, observed_day), None)
            recommendation = isolated(issues, "finnhub_recommendation",
                                      lambda: client.recommendation(ticker, observed_day), None)
            beats = isolated(issues, "finnhub_earnings_surprises",
                             lambda: client.earnings_beats(ticker, observed_day), None)
            if earning:
                earnings_estimates[ticker] = earning
                ea["Finnhub 下次财报"] = earning
                ea["财报风险提示"] = finnhub.earnings_warning(earning)
            if recommendation or beats:
                fa_metrics["Finnhub 观察"] = {"source": "Finnhub", "status": "observation",
                                             "observed_at": now, "recommendation": recommendation,
                                             "eps_surprises": beats}
            if recommendation:
                recommendations[ticker] = recommendation
        pa = {"广度": market.get("breadth"), "共振": market.get("resonance"), "波动率": market.get("volatility"), "信用": market.get("credit"),
              "ETF预警": market.get("etf_risk")}
        divergence = (market.get("breadth") or {}).get("背离")
        if divergence:
            pa["广度背离"] = divergence
        dims = {key: sixa.section(key, values, marks, source, stamp) for key, values, source, stamp in (
            ("FA", fa_metrics, "SEC-derived archive / scorecard", fa_metrics.get("财务因子日期")),
            ("TA", ta, ta_source, ta_date),
            ("MA", ma, "Alpaca SIP daily trade aggregates", ma.get("逐笔汇总日期")),
            ("SA", sa, "scorecard / options / news / W3Data observations", card.get("data_date")),
            ("PA", pa, "W3Data derived / Cboe", market.get("as_of")),
            ("EA", ea, "Finnhub / Federal Reserve / BLS / SEC" if provider_enabled
             else "Federal Reserve / BLS / SEC / Legacy" if live else None, now.date() if ea else None))}
        if "当日大单净买估算(百万美元)" not in ma and "DIX 场外卖空代理" not in ma:
            dims["MA"]["status"] = "missing"
        if ticker in formal:
            dims["FA"]["status"] = "validated"
        sqm = sqm_payload(sqm_results, ticker, day)
        analysis_bundle = isolated(
            issues, "v3_analysis_domains",
            lambda: v3_adapter.load_bundle(ticker),
            None,
        )
        if analysis_bundle is None:
            v3_analysis = {"schema_version": "sqrc.analysis_bundle.v1", "status": "unavailable",
                           "as_of": None, "source": "quant_lab.v3.run_all_domains", "domains": {}}
        else:
            domain_results = isolated(
                issues, "v3_analysis_domains_run",
                lambda: run_all_domains(analysis_bundle),
                {},
            )
            v3_analysis = {
                "schema_version": "sqrc.analysis_bundle.v1",
                "status": v3_bundle_status(analysis_bundle, domain_results, day),
                "as_of": analysis_bundle.get("kline").as_of if analysis_bundle.get("kline") else None,
                "source": "quant_lab.v3.run_all_domains / DataCenterAdapter",
                "domains": {name: result.to_dict() for name, result in domain_results.items()},
            }
        results[ticker] = {"price": ta.get("收盘"), "price_as_of": ta_date, "price_source": ta_source,
                           "dimensions": dims, "formal_score": formal.get(ticker), "sqm": sqm,
                           "analysis": v3_analysis,
                           "key_levels": levels, "historical_win_rate": isolated(
                               issues, "ml_archive", lambda: blocks.model_block(ticker, day, ml), {}) if ml else {},
                           "options_gex": isolated(issues, "GEX", lambda: sixa.option_snapshot(ROOT, ticker, day), {}),
                           "unavailable": sorted(issues)}
    if archive_recommendation:
        watchlist = ROOT / "watchlist.txt"
        if client is not None and client.token and watchlist.is_file():
            from quant_lab.scanners import read_watchlist

            for ticker in checked_tickers([*tickers, *read_watchlist(watchlist)]):
                if ticker in tickers:
                    continue
                recommendation = isolated(errors, f"finnhub_rec_{ticker}",
                                          lambda: client.recommendation(ticker, now.date()), None)
                earning = isolated(errors, f"finnhub_eps_{ticker}",
                                   lambda: client.next_earnings(ticker, now.date()), None)
                if recommendation:
                    recommendations[ticker] = recommendation
                if earning:
                    earnings_estimates[ticker] = earning
        isolated(errors, "finnhub_archive",
                 lambda: finnhub.archive_recommendations(ROOT, now, recommendations), None)
        isolated(errors, "finnhub_eps_archive",
                 lambda: finnhub.archive_eps(ROOT, now, earnings_estimates), None)
    probabilities = isolated(errors, "market_forecast", lambda: sixa.market_probabilities(ROOT / "data/forecast/spy_oos.csv", day), {})
    market["probabilities"] = probabilities or {"status": "missing"}
    rotation = isolated(errors, "sector_rotation", lambda: sector_rotation.latest(tape["Close"]), {}) if "Close" in tape else {}
    market["sector_rotation"] = rotation or {"status": "missing"}
    return sixa.attach_intraday({"schema_version": "2.0", "generated_at": now, "last_allowed_close": day,
                                 "training_status": sixa.FROZEN, "formal_model_registry": sixa.FORMAL_MODELS,
                                 "market": market, "instruments": results, "unavailable": sorted(errors)}, flow)


def sqm_payload(results: dict[str, dict], ticker: str, as_of) -> dict:
    """Project the shared SQM decision into the sixa.json extension contract."""
    result = current_result(results, ticker, as_of)
    return {"status": result["status"], "as_of": result["as_of"],
            "conclusion": result["conclusion"], "position_pct": round(result["position"] * 100, 2),
            "source": "data/resonance_board.csv",
            **({"last_exit": result["last_exit"]} if result.get("last_exit") else {})}

def requested_reports(tickers):
    vals = checked_tickers(tickers)
    snapshot = make_snapshot(vals, pd.Timestamp.now(tz=alpaca_data.NY))
    dest = ROOT / "shared/多空清单"
    sixa.write_json(dest / "analysis.json", snapshot)
    summary = []
    for ticker, row in snapshot["instruments"].items():
        formal = row["formal_score"]
        lean = formal["label"] if formal else "无经验证打分"
        lines = [f"# {ticker} 6A V2.0", "", f"**正式评分** {lean}"]
        for dim, part in row["dimensions"].items():
            lines.extend(["", f"## {dim} {part['label']}"])
            lines.extend(f"- {sig['direction']} {sig['description']}（观察）" for sig in part["signals"])
            for key, value in part["metrics"].items():
                if value is not None:
                    lines.append(f"- {key} {sixa.clean(value)}")
            if part["status"] == "missing":
                lines.append("- 数据缺失")
        levels = row["key_levels"]
        lines += ["", "## 关键价位（观察）"]
        for key, label in (("support", "支撑"), ("resistance", "阻力")):
            lines.extend(f"- {label} {entry['price']:.2f}（{entry.get('basis') or '已归档'}）"
                         for entry in levels.get(key, []))
        if row["options_gex"]:
            gex = row["options_gex"]
            lines += ["", f"## 期权 GEX（观察，{gex['as_of']}）", f"- 标的上涨 1% 的估算敞口 {gex['gex_usd_per_1pct']:,.0f} 美元"]
        hist = row["historical_win_rate"]
        if hist:
            lines += ["", "## 冻结模型历史档位（零票）",
                      f"- 验证期同档 {hist['月数']} 个月，上涨比例 {hist['上涨概率']:.1%}，跑赢中位数比例 {hist['看多概率']:.1%}"]
        lines.extend(["", "[这一批标的的统一结果](analysis.json)"])
        (dest / f"{ticker}.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
        observations = [item for part in row["dimensions"].values() for item in part["signals"]]
        long = [item["description"] for item in observations if item["direction"] == "多"]
        short = [item["description"] for item in observations if item["direction"] == "空"]
        summary.append({"代码": ticker, "收盘": row["price"], "偏多信号": "；".join(long), "偏空信号": "；".join(short),
                        "偏多项": len(long), "偏空项": len(short), "倾向": lean,
                        "正式净票": formal["net_votes"] if formal else None})
    pd.DataFrame(summary).to_csv(dest / "汇总.csv", index=False, encoding="utf-8-sig")


def checked_tickers(tickers):
    tickers = list(dict.fromkeys(t.upper().replace(".", "-") for t in tickers))
    if not tickers or any(not re.fullmatch(r"[A-Z0-9][A-Z0-9-]{0,9}", t) for t in tickers):
        raise ValueError("请使用有效股票代码。")
    return tickers


def refresh_sqm(snapshot: dict, now) -> dict:
    """Re-project the published SQM block from the latest data/resonance_board.csv.

    The intraday refresh only updates flow, so a snapshot built before the day's
    resonance board was published kept a stale SQM block. Scoring is untouched:
    this reuses the same reader and projection as the full snapshot."""
    try:
        results = load_formal_results(ROOT / "data/resonance_board.csv")
    except Exception:
        return snapshot
    if not results:
        return snapshot
    day = pd.Timestamp(expected_completed_session(now)).date()
    for ticker, row in (snapshot.get("instruments") or {}).items():
        if isinstance(row, dict):
            row["sqm"] = sqm_payload(results, ticker, day)
    return snapshot


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--offline", action="store_true", help="只汇总仓库中已有产物")
    parser.add_argument("--intraday", action="store_true", help="只刷新现有快照的盘中资金")
    parser.add_argument("--archive-recommendations", action="store_true", help="保存当日 Finnhub 推荐趋势派生值")
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args()
    now = pd.Timestamp.now(tz=alpaca_data.NY)
    if args.intraday:
        if args.offline:
            parser.error("--intraday 需要行情接口")
        snapshot = sixa.read_json(args.out)
        if snapshot.get("schema_version") != "2.0":
            parser.error("先生成完整 6A V2 快照")
        flow = intraday_flow(list(snapshot["instruments"]), now)
        sixa.attach_intraday(snapshot, flow)
        refresh_sqm(snapshot, now)
    else:
        snapshot = make_snapshot(default_tickers(ROOT), now, live=not args.offline,
                                 archive_recommendation=args.archive_recommendations)
    sixa.write_json(args.out, snapshot)
    if not args.intraday and args.out.resolve() == OUT.resolve():
        from scripts import sixa_overview

        sixa_overview.write_report(snapshot, ROOT)
    print(f"{args.out}: {len(snapshot['instruments'])} instruments, intraday {snapshot['intraday']['status']}")


if __name__ == "__main__":
    main()
