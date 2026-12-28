"""Point-in-time data and display helpers for the five-dimension report."""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

from quant_lab import alpaca_data, fundamentals_pit as pit, sec_edgar, sec_smart_money, sixa

TAGS = {
    "rev": pit.REV_TAGS, "ni": pit.NI_TAGS, "ocf": pit.OCF_TAGS, "gp": pit.GP_TAGS,
    "cogs": pit.COGS_TAGS, "assets": pit.ASSET_TAGS,
    "capex": ["PaymentsToAcquirePropertyPlantAndEquipment"],
    "cash": ["CashAndCashEquivalentsAtCarryingValue"],
    "debt_long": ["LongTermDebtNoncurrent", "LongTermDebt"],
    "debt_current": ["LongTermDebtCurrent", "ShortTermBorrowings"],
    "equity": ["StockholdersEquity", "StockholdersEquityIncludingPortionAttributableToNoncontrollingInterest"],
    "ca": ["AssetsCurrent"], "cl": ["LiabilitiesCurrent"], "liabilities": ["Liabilities"],
    "ebit": ["OperatingIncomeLoss"], "retained": ["RetainedEarningsAccumulatedDeficit"],
    "tax": ["IncomeTaxExpenseBenefit"], "pretax": ["IncomeLossFromContinuingOperationsBeforeIncomeTaxesExtraordinaryItemsNoncontrollingInterest"],
    "buyback": ["PaymentsForRepurchaseOfCommonStock", "PaymentsForRepurchaseOfEquity"],
    "issuance": ["ProceedsFromStockOptionsExercised", "ProceedsFromIssuanceOfCommonStock"],
}
FUNDS = {"MSFT": "XLK", "AAPL": "XLK", "NVDA": "XLK", "AMD": "XLK", "GOOGL": "XLC",
         "META": "XLC", "TSLA": "XLY", "AMZN": "XLY", "VST": "XLU"}


def day_value(value, cutoff):
    try:
        day = pd.Timestamp(value)
        if pd.isna(day):
            return None
        if day.tzinfo is not None:
            day = day.tz_convert(alpaca_data.NY).tz_localize(None)
        return day.normalize() if day.normalize() <= pd.Timestamp(cutoff) else None
    except (ValueError, TypeError):
        return None


def cutoff_snapshot(root, day):
    doc = sixa.read_json(root / "docs/sixa.json") or {}
    return doc if day_value(doc.get("generated_at"), day) is not None else {}


def dated_csv(path, col, day):
    if not path.is_file():
        return pd.DataFrame()
    data = pd.read_csv(path, encoding="utf-8-sig")
    if col not in data:
        return pd.DataFrame()
    data[col] = pd.to_datetime(data[col], errors="coerce")
    return data.loc[data[col].le(pd.Timestamp(day))].sort_values(col, kind="stable")


def divided(a, b):
    return a / b if pd.notna(a) and pd.notna(b) and b > 0 else np.nan


def label_number(v, percent=False):
    if not pd.notna(v) or not np.isfinite(v):
        return "—"
    return f"{v:.2%}" if percent else f"{v:,.2f}"


def flow_frame(root, ticker, dates):
    if len(dates) == 0:
        return pd.DataFrame()
    name = root / "data/flow" / f"{ticker}.csv"
    if not name.is_file():
        name = root / "data/flow" / f"{ticker.replace('-', '.')}.csv"
    frame = dated_csv(name, "日期", dates[-1])
    if frame.empty:
        return frame
    return frame.drop_duplicates("日期", keep="last").set_index("日期").reindex(dates)


def flow_ratios(frame):
    if frame.empty or not {"大单净买", "成交额"}.issubset(frame):
        return {5: np.nan, 15: np.nan}
    turnover = frame["成交额"].where(frame["成交额"].gt(0))
    big = frame["大单净买"].where(turnover.notna())
    return {n: divided(big.tail(n).sum(min_count=n), turnover.tail(n).sum(min_count=n)) for n in (5, 15)}


def flow_dual_windows(frame, windows=(1, 5, 20, 60), *, sessions=None):
    """Return dual-basis (`全部` vs `去掉到期日`) 1/5/20/60d large-order net buy & ratios without mutating `frame`."""
    from quant_lab.opex_calendar import flow_windows_dual
    return flow_windows_dual(frame, windows=windows, sessions=sessions)


def option_state(history, closes, dates):
    if history.empty:
        return pd.Series(np.nan, index=dates)
    h = history.drop_duplicates("日期", keep="last").set_index("日期")
    rv = np.log(closes.reindex(dates)).diff().rolling(20).std() * np.sqrt(252)
    iv = h["ATM_IV"].reindex(dates)
    skew = h["偏度"].reindex(dates)
    return pd.Series(np.where(iv.gt(rv) & skew.ge(.05), -1, 0), index=dates).where(
        iv.notna() & skew.notna() & rv.notna())


def option_block(root, ticker, prices, day, snapshot):
    history = dated_csv(root / "data/options_hist" / f"{ticker}.csv", "日期", day)
    lines = ["| 期权指标 | 最新可用读数 |", "|---|---|"]
    rows, answer = {}, "历史期权读数缺失"
    if not history.empty:
        one = history.iloc[-1]
        date = one["日期"]
        prior = history.loc[history["日期"].lt(date)].tail(252)["ATM_IV"].dropna()
        iv = one.get("ATM_IV", np.nan)
        cutoff_prices = prices.loc[:date, "Close"]
        rv = np.log(cutoff_prices).diff().rolling(20).std().iloc[-1] * np.sqrt(252) if len(cutoff_prices) else np.nan
        rank = prior.le(iv).mean() if len(prior) >= 120 and pd.notna(iv) else np.nan
        rows = {"Alpaca 历史日期": str(date.date()), "平值 IV（约 30 天）": label_number(iv, True),
                "平值 IV 近一年分位": label_number(rank, True),
                "20 日已实现波动（年化）": label_number(rv, True), "IV−已实现波动": label_number(iv - rv, True),
                "看跌/看涨成交量": label_number(one.get("PC成交")),
                "近似 90% 看跌−110% 看涨 IV": label_number(one.get("偏度"), True),
                "25Δ 看跌−看涨 IV": label_number(one.get("skew_25_delta"), True),
                "60 日−30 日期限结构": label_number(one.get("iv_60", np.nan) - one.get("iv_30", np.nan), True)}
        if pd.notna(iv):
            answer = f"{date.date()} 平值 IV {iv:.1%}，IV 减已实现波动 {label_number(iv - rv, True)}"
    gex = snapshot.get("instruments", {}).get(ticker, {}).get("options_gex") or {}
    if day_value(gex.get("as_of"), day) is not None:
        rows.update({"GEX 估算日期": str(gex["as_of"]), "GEX 归档来源": str(gex.get("source", "—")).replace("|", "／"),
                     "GEX 估算美元 / 价格变化 1%": label_number(gex.get("gex_usd_per_1pct")),
                     "看涨墙 / 看跌墙": f"{label_number(gex.get('call_wall'))} / {label_number(gex.get('put_wall'))}",
                     "GEX 翻转位": label_number(gex.get("flip"))})
    for key, value in rows.items():
        lines.append(f"| {key} | {value} |")
    score = option_state(history, prices["Close"], prices.index).iloc[-1]
    return answer, lines if rows else ["近期可用期权档案留空。"], int(score) if pd.notna(score) else None


@lru_cache(maxsize=1)
def ticker_map():
    return sec_smart_money.ticker_cik()


def issuer_cik(ticker):
    ids = ticker_map()
    return ids.get(ticker) or ids.get(ticker.replace("-", "."))


def fundamental_inputs(ticker):
    cik = issuer_cik(ticker)
    return sec_edgar.fetch_company_facts_by_cik(cik) if cik else {}


def insider_summary(ticker, day, limit=24):
    """Derive P/S totals from filings known strictly before the report session."""
    cik = issuer_cik(ticker)
    if not cik:
        return None
    cutoff = pd.Timestamp(day)
    filings = sec_edgar.list_filings(cik)
    recent = filings.loc[filings.filingDate.ge(cutoff - pd.Timedelta(days=90))
                         & filings.filingDate.lt(cutoff)].sort_values("filingDate", ascending=False)
    totals = {"P": 0., "S": 0.}
    read = 0
    for _, row in recent.head(limit).iterrows():
        try:
            xml = sec_edgar._get(row.xml_url)
            if b"<aff10b5One>1</aff10b5One>" in xml or b"<aff10b5One>true</aff10b5One>" in xml:
                read += 1
                continue
            transactions = sec_edgar.parse_form4(xml)
        except Exception:
            continue
        read += 1
        if len(transactions):
            use = transactions.loc[(transactions.isDirector | transactions.isOfficer) & transactions.code.isin(totals)]
            amounts = (use.shares * use.price).groupby(use.code).sum()
            for code, dollars in amounts.items():
                totals[code] += dollars
    return totals, read, len(recent)


def fundamental_tables(facts):
    tables = {k: pit._rows(facts, tags, "USD") for k, tags in TAGS.items()}
    tables["shares"] = pit.shares_events(facts)
    tables["eps"] = pit.quarterly_eps(facts)
    tables["sue"] = pit.sue_events(tables["eps"])
    return tables


def comparable(series, period):
    if pd.isna(period) or series.empty:
        return np.nan
    end = series.index
    keep = series[abs((end - period).days) <= 12]
    return keep.iloc[-1] if len(keep) else np.nan


def metrics_at(tables, day, spot):
    # companyfacts has a filing date, with no reliable release time. Use strictly earlier dates.
    cutoff = pd.Timestamp(day)
    available = {k: table.loc[table.filed.lt(cutoff)] for k, table in tables.items()}
    def annual(k):
        tab = available[k]
        duration = pit._duration(tab, 350, 380) if "days" in tab else tab
        return duration.set_index("end").val

    def instant(k):
        return pit._instant(available[k]).set_index("end").val

    dates = annual("ni").index
    period = dates[-1] if len(dates) else pd.NaT
    prev = period - pd.DateOffset(years=1)
    def ann(k, end=period):
        return comparable(annual(k), end)

    def bal(k, end=period):
        return comparable(instant(k), end)

    current = {k: ann(k) for k in ("rev", "ni", "ocf", "gp", "cogs", "capex", "ebit", "tax", "pretax")}
    old = {k: ann(k, prev) for k in current}
    a, a0, a00 = bal("assets"), bal("assets", prev), bal("assets", prev - pd.DateOffset(years=1))
    end_current = instant("assets").index.max() if len(instant("assets")) else pd.NaT
    equity = bal("equity", end_current)
    cash = bal("cash", end_current)
    debt = bal("debt_long", end_current) + bal("debt_current", end_current)
    shares = available["shares"].sort_values("filed")
    count = shares.shares.iloc[-1] if len(shares) else np.nan
    count_old = shares.loc[shares.filed.le(cutoff - pd.DateOffset(years=1)), "shares"]
    market = spot * count
    ebit, ni, ocf = current["ebit"], current["ni"], current["ocf"]
    rev, rev0 = current["rev"], old["rev"]
    gp = current["gp"] if pd.notna(current["gp"]) else rev - current["cogs"]
    gp0 = old["gp"] if pd.notna(old["gp"]) else rev0 - old["cogs"]
    cf = ocf - current["capex"]
    taxes = divided(current["tax"], current["pretax"])
    ratio = lambda key: divided(bal(key), a)
    out = {
        "period": period, "earnings_yield": divided(ni, market), "ev_ebit": divided(market + debt - cash, ebit),
        "pb": divided(market, equity), "fcf_yield": divided(cf, market), "margin": divided(gp, rev),
        "roic": divided(ebit * (1 - taxes), equity + debt - cash), "cash_quality": divided(ocf - ni, a),
        "asset_growth": divided(a, a0) - 1, "buyback": ann("buyback"), "issuance": ann("issuance"),
        "altman": 1.2 * (ratio("ca") - ratio("cl")) + 1.4 * ratio("retained")
                  + 3.3 * divided(ebit, a) + .6 * divided(market, bal("liabilities")) + divided(rev, a),
        "sue": available["sue"].sort_values("filed").SUE.iloc[-1] if len(available["sue"]) else np.nan,
    }

    def compare(x, y):
        return bool(x > y) if pd.notna(x) and pd.notna(y) else None

    avg_assets, avg_old = (a + a0) / 2, (a0 + a00) / 2
    roa, old_roa = divided(ni, avg_assets), divided(old["ni"], avg_old)
    f_score = {"ROA 为正": compare(roa, 0), "经营现金流为正": compare(ocf, 0),
               "ROA 改善": compare(roa, old_roa), "经营现金流高于净利润": compare(ocf, ni),
               "长期负债率下降": compare(divided(bal("debt_long", prev), a0), divided(bal("debt_long"), a)),
               "流动比率提高": compare(divided(bal("ca"), bal("cl")), divided(bal("ca", prev), bal("cl", prev))),
               "流通股未增加（披露股数代理）": compare(count_old.iloc[-1] + 1, count) if len(count_old) else None,
               "毛利率提高": compare(divided(gp, rev), divided(gp0, rev0)),
               "资产周转提高": compare(divided(rev, avg_assets), divided(rev0, avg_old))}
    out["f_score"] = f_score

    for key in ("rev", "eps", "fcf"):
        if key == "eps":
            series = available["eps"].sort_values("filed").drop_duplicates("end", keep="last").set_index("end").val.sort_index()
        else:
            def quarter(k):
                tab = available[k]
                q = pit._duration(tab, 75, 105).set_index("end").val.to_dict()
                accum = tab.loc[tab.days.between(160, 385)]
                for _, row in accum.sort_values("days").iterrows():
                    prior_q = tab.loc[tab.start.eq(row.start) & (row.end - tab.end).dt.days.between(75, 105)]
                    if row.end not in q and len(prior_q):
                        q[row.end] = row.val - prior_q.iloc[-1].val
                return pd.Series(q, dtype=float).sort_index()
            series = quarter("rev") if key == "rev" else (quarter("ocf") - quarter("capex")).dropna()
        if len(series):
            d = series.index[-1]
            for n, offset in (("yoy", pd.DateOffset(years=1)), ("qoq", pd.DateOffset(months=3))):
                prior = comparable(series, d - offset)
                out[f"{key}_{n}"] = divided(series.iloc[-1] - prior, abs(prior))
    return out


def revisions(root, folder, ticker, cutoff, value):
    files = sorted((root / "data/finnhub" / folder).glob("*.csv"))
    if not files:
        return None, np.nan
    tabs = []
    for path in files:
        day = day_value(path.stem, cutoff)
        if day is not None and (pd.Timestamp(cutoff) - day).days <= 50:
            tabs.append(pd.read_csv(path))
    if not tabs:
        return None, np.nan
    data = pd.concat(tabs, ignore_index=True)
    stamp = pd.to_datetime(data.observed_at, errors="coerce", utc=True)
    stamp = stamp.dt.tz_convert(alpaca_data.NY).dt.tz_localize(None)
    data = data.loc[data.ticker.eq(ticker) & stamp.lt(pd.Timestamp(cutoff))].assign(stamp=stamp)
    data = data.sort_values("stamp").dropna(subset=[value])
    if data.empty:
        return None, np.nan
    last = data.iloc[-1]
    prior = data.loc[data.stamp.le(last.stamp - pd.DateOffset(months=1))]
    if value == "eps_estimate":
        prior = prior.loc[prior.fiscal_year.eq(last.fiscal_year) & prior.fiscal_quarter.eq(last.fiscal_quarter)]
    return last, last[value] - prior.iloc[-1][value] if len(prior) else np.nan


VALUATION = {"earnings_yield": "盈利收益率", "ev_ebit": "EV/EBIT", "pb": "P/B", "fcf_yield": "FCF 收益率"}


def fundamental_block(root, ticker, day, snapshot):
    item = snapshot.get("instruments", {}).get(ticker, {})
    fa = item.get("dimensions", {}).get("FA", {}).get("metrics", {})
    score = fa.get("价值分")
    decision = item.get("formal_score") or {}
    lines = [f"- 正式价值因子入选：{'是' if decision.get('net_votes', 0) > 0 else '当前无正式入选记录'}。"
             f" 存档价值分 {label_number(score)}。"]
    out, historical = {}, []
    try:
        facts = fundamental_inputs(ticker)
        if facts:
            tables = fundamental_tables(facts)
            prices = alpaca_data.bars([ticker.replace("-", ".")], str((pd.Timestamp(day) - pd.DateOffset(years=5)).date()),
                                     pd.Timestamp(day) + pd.Timedelta(hours=20), adjustment="raw").get(ticker.replace("-", "."))
            raw = prices["Close"] if prices is not None else pd.Series(dtype=float)
            raw.index = raw.index.tz_localize(None).normalize() if len(raw) else raw.index
            raw = raw.loc[:str(day)]
            out = metrics_at(tables, day, raw.iloc[-1] if len(raw) and raw.index[-1] == pd.Timestamp(day) else np.nan)
            if len(raw):
                selected = raw[raw.index < pd.Timestamp(day)]
                monthly = selected.groupby(selected.index.to_period("M")).tail(1)
                for date, spot in monthly.items():
                    historical.append({k: v for k, v in metrics_at(tables, date, spot).items() if k in VALUATION})
    except Exception as exc:
        lines.append(f"- SEC PIT / Alpaca 原价未完整返回（{type(exc).__name__}）。")
    date = out.get("period")
    if pd.notna(date):
        lines.append(f"- 年度财务期 {date.date()}。申报日早于信号日的财务数字用于计算。")
    lines += ["", "| 估值 | 读数 | 自身五年分位 | 行业中位数 |", "|---|---:|---:|---:|"]
    peers = dated_csv(root / "data/fundamentals/industry_medians.csv", "as_of", day)
    if not peers.empty:
        peers = peers.loc[peers["ticker"].eq(ticker)]
    hist = pd.DataFrame(historical)
    for key, name in VALUATION.items():
        percent = key.endswith("yield")
        val = out.get(key, np.nan)
        past = hist[key].dropna() if key in hist else pd.Series(dtype=float)
        rank = past.le(val).mean() if len(past) >= 24 and pd.notna(val) else np.nan
        peer = peers.iloc[-1].get(key, np.nan) if len(peers) else np.nan
        lines.append(f"| {name} | {label_number(val, percent)} | {label_number(rank, True)} | {label_number(peer, percent)} |")
    lines += ["", "| 质量 | 读数 |", "|---|---:|"]
    for key, name in {"margin": "毛利率", "roic": "ROIC", "cash_quality": "现金含量（经营现金流减净利润 / 资产）",
                      "asset_growth": "资产同比", "altman": "Altman Z（经典式）"}.items():
        lines.append(f"| {name} | {label_number(out.get(key), key != 'altman')} |")
    checks = out.get("f_score") or dict.fromkeys(["ROA 为正", "经营现金流为正", "ROA 改善", "经营现金流高于净利润",
             "长期负债率下降", "流动比率提高", "流通股未增加（披露股数代理）", "毛利率提高", "资产周转提高"])
    count = sum(x is not None for x in checks.values())
    lines += ["", f"- Piotroski F 分：{sum(x is True for x in checks.values())}/{count}（覆盖 {count}/9 项）。",
              *[f"  - {key} {'✓' if value else '×' if value is not None else '—'}" for key, value in checks.items()],
              "", "| 成长与预期 | 同比 | 环比 |", "|---|---:|---:|"]
    for key, name in {"rev": "季度营收", "eps": "季度 EPS", "fcf": "季度 FCF"}.items():
        lines.append(f"| {name} | {label_number(out.get(key+'_yoy'), True)} | {label_number(out.get(key+'_qoq'), True)} |")
    lines.append(f"- SUE {label_number(out.get('sue',fa.get('SUE')))}。")
    for directory, field, name in [("recommendation", "buy_share", "买入推荐占比"),
                                    ("eps_estimates", "eps_estimate", "下一财季 EPS")]:
        row, change = revisions(root, directory, ticker, day, field)
        if row is None:
            lines.append(f"- Finnhub {name}及月变化 —。")
        else:
            percent = field == "buy_share"
            lines.append(f"- Finnhub {name} {label_number(row[field], percent)}，"
                         f"月变化 {label_number(change, percent)}，记录日期 {row.stamp.date()}。")
    fin = fa.get("Finnhub 观察") or {}
    comparable_beat = fin.get("eps_surprises")
    if comparable_beat and day_value(fin.get("observed_at"), day):
        lines.append(f"- 最近可比较 {comparable_beat['comparable_quarters']} 季中超预期 {comparable_beat['beats']} 季。")
    lines += [f"- 申报年度回购 {label_number(out.get('buyback'))} 美元，股权发行相关现金流 {label_number(out.get('issuance'))} 美元。",
              "- 内部人公开市场买卖 / 13F 增持："]
    for folder, name in [("form4", "Form 4"), ("13f", "13F")]:
        events = dated_csv(root / "data/fundamentals" / f"{folder}.csv", "filed", day)
        if not events.empty:
            events = events.loc[events["ticker"].eq(ticker) & events.filed.lt(pd.Timestamp(day))].tail(3)
        readings = "，".join(f"{row['filed'].date()} {row.get('summary', '')}" for _, row in events.iterrows())
        if not readings and folder == "form4" and out:
            try:
                result = insider_summary(ticker, day)
                if result:
                    totals, read, total = result
                    readings = f"最近 90 日读取 {read}/{total} 份，高管及董事申报买入 ${totals['P']:,.0f}、卖出 ${totals['S']:,.0f}"
                    if total and not read:
                        readings = f"近 90 日有 {total} 份申报，文件读取留空"
            except Exception:
                pass
        lines.append(f"  - {name} {readings or '—'}")
    answer = f"营收同比 {label_number(out.get('rev_yoy'), True)}，FCF 同比 {label_number(out.get('fcf_yoy'), True)}，SUE {label_number(out.get('sue', fa.get('SUE')))}"
    return answer, lines, 1 if decision.get("net_votes", 0) > 0 else None
