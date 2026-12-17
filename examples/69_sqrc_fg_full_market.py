"""Run the SQRC-FG all-market study on frozen local Alpaca/Release caches."""
from __future__ import annotations

import argparse
import gc
import hashlib
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import duckdb

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from quant_lab import sqrc_fg_study as study


def sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def price_inputs(path: Path):
    payload = pd.read_pickle(path)
    metadata, prices = payload["metadata"], payload["prices"]
    if metadata.get("source") != "alpaca" or metadata.get("feed") != "SIP":
        raise ValueError("价格缓存必须是 Alpaca SIP 单源")
    panels = {k: v.sort_index().loc[pd.Timestamp("2016-01-01"):]
              for k, v in prices.items() if k in {"Open", "High", "Low", "Close", "Volume"}}
    return metadata, panels


def dated_long(path: Path, sessions: pd.DatetimeIndex, field: str) -> dict[str, pd.DataFrame]:
    frame = pd.read_parquet(path)
    frame["date"] = pd.to_datetime(frame["date"]).dt.normalize()
    out = {}
    for ticker, group in frame.groupby("ticker", sort=False):
        p = group.drop_duplicates("date", keep="last").set_index("date")[field]
        out[ticker] = p.reindex(sessions)
    return out


def member_panel(path: Path, sessions: pd.DatetimeIndex, columns: pd.Index) -> tuple[pd.DataFrame, pd.Timestamp]:
    history = pd.read_csv(path, parse_dates=["date"]).sort_values("date")
    cutoff = history.date.max()
    out = pd.DataFrame(False, index=sessions, columns=columns)
    source = {pd.Timestamp(r.date): set(str(r.tickers).split(",")) for r in history.itertuples()}
    last = set()
    for day in sessions:
        if day in source:
            last = source[day]
        if day <= cutoff:
            valid = last.intersection(columns)
            if valid:
                out.loc[day, list(valid)] = True
    return out, pd.Timestamp(cutoff)


def matrix_from_series(series: dict[str, pd.Series], sessions: pd.DatetimeIndex,
                       columns: pd.Index) -> pd.DataFrame:
    return pd.DataFrame({ticker: s for ticker, s in series.items() if ticker in columns}, index=sessions)


def summarize_event_batch(raw_event_rows, opens, closes, sessions, tickers,
                          member_array, ticker_positions):
    if not raw_event_rows:
        return pd.DataFrame()
    raw_events = pd.DataFrame(raw_event_rows, columns=["模型", "ticker", "date", "signal", "hurst", "股性", "pos", "PIT_SP500"])
    event_rows = []
    open_values = opens.to_numpy(dtype=float, copy=False)
    close_values = closes.to_numpy(dtype=float, copy=False)
    for pos, day_events in raw_events.groupby("pos", sort=False):
        need_rank = day_events["模型"].eq("SQRC-FG V1.1").any()
        ranked = None
        if need_rank:
            weighted = np.zeros(len(tickers), dtype=float)
            valid_rs = np.ones(len(tickers), dtype=bool)
            for lookback, weight in ((63, .4), (126, .2), (189, .2), (252, .2)):
                if pos < lookback:
                    valid_rs[:] = False
                    break
                now = close_values[pos]
                before = close_values[pos - lookback]
                ret = np.divide(now, before, out=np.full_like(now, np.nan), where=np.isfinite(before) & (before != 0)) - 1
                valid_rs &= np.isfinite(ret)
                weighted += weight * ret
            ranked = pd.Series(np.nan, index=tickers, dtype=float)
            if valid_rs.any():
                ranked.loc[tickers[valid_rs]] = pd.Series(weighted[valid_rs], index=tickers[valid_rs]).rank(pct=True) * 100
        for event in day_events.itertuples(index=False):
            rank = ranked.get(event.ticker, np.nan) if ranked is not None else np.nan
            class_group = (("趋势型且RS≥80" if event.股性 == "趋势型" and rank >= 80 else
                            "趋势型且RS<80" if event.股性 == "趋势型" else event.股性)
                           if event.模型 == "SQRC-FG V1.1" else "全部")
            for horizon in study.HORIZONS:
                entry_pos, exit_pos = int(pos) + 1, int(pos) + horizon + 1
                col = ticker_positions[event.ticker]
                entry = open_values[entry_pos, col] if entry_pos < len(sessions) else np.nan
                asset_exit = open_values[exit_pos, col] if exit_pos < len(sessions) else np.nan
                actual_exit_pos = exit_pos
                if not np.isfinite(asset_exit) and exit_pos < len(sessions):
                    prior = close_values[entry_pos:exit_pos, col]
                    valid_prior = np.flatnonzero(np.isfinite(prior))
                    if len(valid_prior):
                        actual_exit_pos = entry_pos + int(valid_prior[-1])
                        asset_exit = prior[valid_prior[-1]]
                if exit_pos >= len(sessions):
                    actual_exit_pos = -1
                asset = (asset_exit / entry * (1 - study.COST) / (1 + study.COST) - 1
                         if np.isfinite(entry) and entry > 0 and np.isfinite(asset_exit) and asset_exit > 0 else np.nan)
                benchmark = study.benchmark_to_exit(opens, closes, int(pos), horizon,
                                                    actual_exit_pos if actual_exit_pos >= 0 else None)
                excess = asset - benchmark if np.isfinite(asset) and np.isfinite(benchmark) else np.nan
                event_rows.append((event.模型, event.ticker, event.date, sessions[entry_pos] if entry_pos < len(sessions) else pd.NaT,
                                   event.signal, class_group,
                                   horizon, asset, excess, exit_pos if exit_pos < len(sessions) else -1,
                                   event.PIT_SP500, actual_exit_pos))
    result = pd.DataFrame(event_rows, columns=["模型", "ticker", "date", "entry_date", "signal", "group", "horizon", "net_return", "excess", "planned_exit_pos", "PIT_SP500", "exit_pos"])
    result["exit_date"] = result.exit_pos.map(lambda i: sessions[i] if 0 <= i < len(sessions) else pd.NaT)
    result["wins"] = result.net_return.gt(0).astype(int)
    result["excess_wins"] = result.excess.gt(0).astype(int)
    keys = ["模型", "signal", "horizon", "group", "date", "entry_date", "exit_date"]
    summaries = []
    for sample, part in (("all", result), ("pit", result[result.PIT_SP500])):
        part = part.dropna(subset=["excess", "net_return"])
        if part.empty:
            continue
        summary = part.groupby(keys, sort=False).agg(
            event_count=("excess", "count"), sum_excess=("excess", "sum"),
            sum_return=("net_return", "sum"), wins=("wins", "sum"),
            excess_wins=("excess_wins", "sum")
        ).reset_index()
        summary["sample"] = sample
        summaries.append(summary)
    del result, event_rows, raw_events
    return pd.concat(summaries, ignore_index=True) if summaries else pd.DataFrame()


def build_report(prices_path: Path, members_path: Path, option_path: Path,
                 finra_path: Path, output: Path, smoke: bool = False) -> None:
    meta, px = price_inputs(prices_path)
    if smoke:
        columns = pd.Index(["SPY", "TLT"] + sorted(set(px["Close"].columns) - {"SPY", "TLT"})[:16])
        px = {key: value.reindex(columns=columns) for key, value in px.items()}
    close, open_, high, low, volume = (px[k] for k in ("Close", "Open", "High", "Low", "Volume"))
    sessions, tickers = close.index, close.columns
    print(f"loaded Alpaca panel {len(sessions)} sessions x {len(tickers)} tickers", flush=True)
    if not {"SPY", "TLT"}.issubset(tickers):
        raise ValueError("Alpaca 面板缺 SPY/TLT 基准")
    members, member_cutoff = member_panel(members_path, sessions, tickers)

    option = pd.read_parquet(option_path)
    option["date"] = pd.to_datetime(option["date"]).dt.normalize()
    option = option.drop_duplicates(["date", "ticker"], keep="last")
    option_panels = {}
    for field in ("pc_volume", "atm_iv"):
        option_panels[field] = option.pivot(index="date", columns="ticker", values=field).reindex(index=sessions, columns=tickers)
    finra_sql_path = str(finra_path.resolve()).replace("'", "''")
    short_panel = duckdb.sql(f"""
        PIVOT (
          WITH daily AS (
            SELECT date, ticker, AVG(short::DOUBLE / NULLIF(total, 0)) AS ratio
            FROM read_parquet('{finra_sql_path}')
            WHERE date >= DATE '2016-01-01' AND total > 0
            GROUP BY date, ticker
          ), rolled AS (
            SELECT date, ticker,
                   AVG(ratio) OVER (PARTITION BY ticker ORDER BY date ROWS BETWEEN 4 PRECEDING AND CURRENT ROW) AS ratio5
            FROM daily
          )
          SELECT date, ticker, ratio5 FROM rolled
        ) ON ticker USING FIRST(ratio5) GROUP BY date
    """).df()
    if "date" not in short_panel:
        raise ValueError("FINRA pivot 缺日期列")
    short_panel = short_panel.set_index(pd.to_datetime(short_panel.pop("date"))).reindex(sessions, columns=tickers)
    print(f"loaded dated option/FINRA panels; FINRA matrix {short_panel.shape}", flush=True)

    member_array = members.to_numpy(bool)
    ticker_positions = {ticker: i for i, ticker in enumerate(tickers)}
    raw_event_rows = []
    summary_chunks = []
    full_event_count = 0
    pit_event_count = 0
    post_pit_date_set = set()
    for ticker_no, ticker in enumerate(tickers, 1):
        base = study.raw_price_components(close[ticker], high[ticker], low[ticker], volume[ticker],
                                          close["SPY"], close["TLT"])
        optional = pd.DataFrame({"pc_volume": option_panels["pc_volume"][ticker],
                                 "atm_iv": option_panels["atm_iv"][ticker]}, index=sessions)
        raw = study.add_optional_components(base, optional, short_panel[ticker])
        model_scores = study.point_in_time_scores(raw)
        type_cache = {}
        for model, score in model_scores.items():
            fear, greed = study.fear_events(score)
            for signal, mask in (("极度恐惧回升", fear), ("极度贪婪", greed)):
                for pos in np.flatnonzero(mask.to_numpy()):
                    if model == "SQRC-FG V1.1" and pos not in type_cache:
                        type_cache[pos] = study.hurst_type(close[ticker].iloc[:pos + 1], 252)
                    hurst, kind = type_cache.get(pos, (np.nan, "全部"))
                    is_pit = bool(member_array[pos, ticker_positions[ticker]])
                    raw_event_rows.append((model, ticker, sessions[pos], signal, hurst, kind, int(pos),
                                           is_pit))
                    if model == "SQRC-FG V1.1":
                        full_event_count += 1
                        pit_event_count += int(is_pit)
                        if sessions[pos] > member_cutoff:
                            post_pit_date_set.add(sessions[pos])
        if ticker_no % 250 == 0 or ticker_no == len(tickers):
            summary_chunks.append(summarize_event_batch(raw_event_rows, open_, close, sessions, tickers,
                                                        member_array, ticker_positions))
            raw_event_rows = []
            gc.collect()
            print(f"scored {ticker_no}/{len(tickers)} tickers", flush=True)
            print(f"batch aggregated; full-model events={full_event_count:,}", flush=True)
    daily_summary = pd.concat(summary_chunks, ignore_index=True)
    keys = ["sample", "模型", "signal", "horizon", "group", "date", "entry_date", "exit_date"]
    daily_summary = daily_summary.groupby(keys, as_index=False, sort=False).agg(
        event_count=("event_count", "sum"), sum_excess=("sum_excess", "sum"),
        sum_return=("sum_return", "sum"), wins=("wins", "sum"), excess_wins=("excess_wins", "sum"))
    stat = []
    for sample, part in daily_summary.groupby("sample", sort=False):
        rows = study.cohort_stats(part, sessions)
        label = "全可用面板（含当前证券名单，幸存者偏差）" if sample == "all" else "时点标普成分子样本"
        for row in rows:
            row["样本"] = label
        stat.extend(rows)
    stat = pd.DataFrame(stat)
    print(f"computed grouped inference rows={len(stat):,}", flush=True)

    opt_cov = int(option["pc_volume"].notna().sum())
    iv_cov = int(option["atm_iv"].notna().sum())
    finra_cov = int(duckdb.sql(f"SELECT COUNT(*) AS n FROM read_parquet('{finra_sql_path}') WHERE total > 0").fetchall()[0][0])
    L = ["# SQRC-FG 全市场事件回测（任务 35）", "",
         "> 新信号均为观察、0 票；本研究不改变正式权重。",
         "", "## 冻结口径与覆盖", "",
         f"- {'SMOKE 流程试跑；不得用于收益结论。' if smoke else '全量运行。'}",
         f"- 价格：Alpaca SIP `{meta.get('feed')}`，{sessions.min():%Y-%m-%d} 至 {sessions.max():%Y-%m-%d}，{len(tickers):,} 个价格列；SHA-256 `{sha(prices_path)}`。",
         f"- PIT 成分：历史 S&P 500 文件截止 {member_cutoff:%Y-%m-%d}，SHA-256 `{sha(members_path)}`；截止后 PIT 子样本停止。",
         f"- 可选数据：options unified pc_volume 非空 {opt_cov:,} 行、atm_iv {iv_cov:,} 行；FINRA short ratio {finra_cov:,} 行。无发布时间戳的数据保守滞后 1 个交易日。输入 SHA-256：options `{sha(option_path)}`，FINRA `{sha(finra_path)}`。",
         "- SQRC-FG V1.1：9 项、五类各 20%、类内等权；rolling 504 sessions 均值/标准差（至少 120 条），z 截 ±2.5，至少 5 项才有分。极度恐惧 ≤25，且 3 个交易日前至今回升 ≥5 分，同一低分区只取首次确认；极度贪婪 ≥75，同一高分区只取首日。",
         "- 收盘信号 → 次日开盘入场，5/20/60 个开盘到开盘交易日退出；单边 0.10% 成本。超额相对同一入场/退出区间的 SPY，发现期 2016–2021、验证期 2022–2026 按真实退出开盘隔离。NW HAC lag=持有期−1；p<0.01 才算统计门槛。股性 Hurst 用截至信号日的滚动 252 日 log-close，<0.45 回归、>0.55 趋势；RS 用 63/126/189/252 日加权强度在当日横截面百分位，趋势 RS≥80 单列。",
         "- 可用 4,428 价格列是当前 Alpaca 可用资产与历史 S&P 合并面板，非完整时点全市场证券主档案；未上市/已退市且非 S&P 的历史覆盖不足，广义结果有幸存者偏差。PIT S&P 子样本作为健全性对照，不代表完整 4,000 只全市场。",
         "", "## 样本概览", "",
         f"完整模型原始事件 {full_event_count:,} 个；其中 PIT 标普成分事件 {pit_event_count:,} 个。另有 {len(post_pit_date_set):,} 个事件日期晚于 PIT 名单截止，未纳入 PIT 子样本。",
         "", "## 主结果（完整 V1.1）", "",
         "下表列发现期与验证期完整模型；净胜率按扣成本后的个股正收益计算，超额胜率按跑赢 SPY 计算。p 值未经全家族多重检验校正，不能凭单项显著晋级。", ""]
    main_stats = stat[stat["模型"].eq("SQRC-FG V1.1")]
    L.append("|样本|阶段|信号|期限|股性/RS组|事件|事件日|净胜率|超额胜率|平均净收益|平均净超额|NW t|p|判定|")
    L.append("|---|---|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---|")
    for r in main_stats.itertuples(index=False):
        L.append(f"|{r.样本}|{r.阶段}|{r.信号}|{r.期限}|{r.分组}|{r.事件数}|{r.事件日}|{r.胜率:.1%}|{r.超额胜率:.1%}|{r.平均净收益:+.2%}|{r.平均净超额:+.2%}|{r.NW_t:.2f}|{r.p:.4g}|{r.判定}|")
    L += ["", "## 分项消融", "",
          "完整分数分别去掉一个可用原始分项后重算；以下报告验证期全部股票的 5/20/60 日恐惧与贪婪事件超额和事件数。属于探索性对比，不作晋级依据。", "",
          "|模型/剔除项|信号|期限|事件数|事件日|平均净收益|平均净超额|NW t|p|", "|---|---|---:|---:|---:|---:|---:|---:|---|"]
    ab = stat[(stat["样本"] == "全可用面板（含当前证券名单，幸存者偏差）") & (stat["阶段"] == "验证") & (stat["分组"] == "全部")]
    for r in ab.itertuples(index=False):
        if r.模型 == "SQRC-FG V1.1" or r.信号 not in ("极度恐惧回升", "极度贪婪"):
            continue
        L.append(f"|{r.模型}|{r.信号}|{r.期限}|{r.事件数}|{r.事件日}|{r.平均净收益:+.2%}|{r.平均净超额:+.2%}|{r.NW_t:.2f}|{r.p:.4g}|")
    L += ["", "## 限制与结论", "",
          "- 五类缺失按可用类别计算，至少 5 个原始项；当前历史期内期权与 FINRA 覆盖不均。单项可用性覆盖统计只反映总行数，不代表横截面均匀。",
          "- 逐项消融有多重比较且股性样本相关；Newey–West 检验仅是预注册门槛的一部分。所有指标仍为观察、0 票，不改 `data/model_registry.json`。",
          "- 可用资产面板不能消除非标普退市证券的幸存者偏差；PIT S&P 子样本和广义当前名单结果分开解释。",
          "", "研究结果仅用于模型验证，不构成投资建议。"]
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text("\n".join(L) + "\n", encoding="utf-8")
    print(f"events={full_event_count:,}; PIT events={pit_event_count:,}; symbols={len(tickers):,}; PIT cutoff={member_cutoff:%Y-%m-%d}; report={output}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--prices", type=Path, default=ROOT / "data_cache/prices_alpaca.pkl")
    p.add_argument("--members", type=Path, default=ROOT / "data_cache/sp500_members.csv")
    p.add_argument("--options", type=Path, default=ROOT / "data_cache/options_unified.parquet")
    p.add_argument("--finra", type=Path, default=ROOT / "data_cache/finra_short.parquet")
    p.add_argument("--output", type=Path, default=ROOT / "backtests/个股恐惧贪婪全市场.md")
    p.add_argument("--smoke", action="store_true", help="少量代码流程试跑，不用于研究结论")
    a = p.parse_args()
    build_report(a.prices, a.members, a.options, a.finra, a.output, smoke=a.smoke)


if __name__ == "__main__":
    main()
