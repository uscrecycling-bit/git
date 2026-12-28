"""G2 全市场统一回测：大单 20 日净买占成交额五分位（全部 vs 去掉月度期权到期日）。

统一回测规则（遵循 quant_lab/backtest_utils.py 与 shared/给Grok和Google的任务-2026-12-22.md）：
- 仅使用仓库内 Alpaca 数据（data/flow/*.csv 与 data/kline/*.csv）；缺值留空，不补造；
- 信号在收盘生成 → 次日开盘入场、持有 h ∈ {5, 20} 交易日后于对应交易日开盘出场；
- 买卖双边各 0.10% 交易成本：净收益 = (Open[t+1+h] / Open[t+1]) * (1 - 0.001)^2 - 1；
- 每日横截面按 20 日大单净买占成交额（“全部”与“去掉到期日”各一组）分五分位 Q1..Q5，计算 Q5−Q1 多空价差；
- 严格按退出日分发现期（exit_date < split_date）与验证期（entry_date >= split_date），跨切分点样本丢弃防泄漏；
- 检验采用 Newey-West 异方差自相关稳健 t 统计量（lags = h - 1）与双侧 p 值，显著门槛 p < 0.01；
- 未过 p < 0.01 明确判“无效”，不修改任何正式评分权重，新信号一律“观察（0 票）”。
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from quant_lab.backtest_utils import newey_west_t, split_cohorts  # noqa: E402
from quant_lab.opex_calendar import (  # noqa: E402
    flow_windows_dual,
    is_monthly_opex,
    load_trading_calendar,
    rolling_flow_dual,
)

ONE_WAY_COST = 0.001
DEFAULT_SPLIT = "2026-07-01"
HORIZONS = (5, 20)
COST_MULT = (1.0 - ONE_WAY_COST) ** 2
G1_SHOWCASE = ("GOOGL", "NVDA", "TSLA", "AAPL", "MSFT", "AMZN", "META", "SPY", "QQQ", "AMD")


def newey_west_t_p(values: pd.Series | np.ndarray, lags: int) -> tuple[float, float]:
    """Compute Newey-West HAC t-statistic (via quant_lab.backtest_utils) and two-sided p-value."""
    s = pd.Series(values, dtype=float).dropna()
    if len(s) < 5:
        return np.nan, np.nan
    t_stat = float(newey_west_t(s, lags=max(int(lags), 0)))
    if not np.isfinite(t_stat):
        return np.nan, np.nan
    p_val = math.erfc(abs(t_stat) / math.sqrt(2.0))
    return t_stat, float(p_val)


def assign_quintiles(series: pd.Series) -> pd.Series:
    """Deterministic cross-sectional 1..5 quintile assignment using rank order."""
    valid = series.dropna()
    n = len(valid)
    if n < 10:
        return pd.Series(np.nan, index=series.index)
    ranks = valid.rank(method="first")
    q = pd.Series(np.ceil(ranks * 5.0 / n).clip(1, 5).astype(int), index=valid.index)
    return q.reindex(series.index)


def build_panel(
    root: Path = ROOT,
    *,
    horizons: tuple[int, ...] = HORIZONS,
    cost: float = ONE_WAY_COST,
) -> tuple[pd.DataFrame, dict]:
    """Load all Alpaca data/flow + data/kline files and build a causal daily panel."""
    flow_dir = root / "data" / "flow"
    kline_dir = root / "data" / "kline"
    cal = load_trading_calendar(root)
    cost_mult = (1.0 - cost) ** 2

    flow_files = sorted(flow_dir.glob("*.csv"))
    records: list[pd.DataFrame] = []
    matched = 0
    eligible = 0
    opex_abs_list: list[float] = []
    non_opex_abs_list: list[float] = []
    opex_signed_list: list[float] = []
    non_opex_signed_list: list[float] = []
    stock_days_count: dict[str, int] = {}

    for fp in flow_files:
        ticker = fp.stem
        kp = kline_dir / f"{ticker}.csv"
        if not kp.is_file():
            continue
        matched += 1
        try:
            fdf = pd.read_csv(fp)
            kdf = pd.read_csv(kp)
        except Exception:  # noqa: BLE001
            continue
        if "日期" not in fdf.columns or "大单净买" not in fdf.columns or "成交额" not in fdf.columns:
            continue
        k_date_col = kdf.columns[0]
        if "Open" not in kdf.columns:
            continue

        fdf = fdf[["日期", "大单净买", "成交额"]].copy()
        fdf["date"] = pd.to_datetime(fdf["日期"], errors="coerce").dt.normalize()
        fdf["大单净买"] = pd.to_numeric(fdf["大单净买"], errors="coerce")
        fdf["成交额"] = pd.to_numeric(fdf["成交额"], errors="coerce")
        fdf = fdf.dropna(subset=["date"]).drop_duplicates(subset=["date"]).sort_values("date")
        if fdf.empty:
            continue

        op_mask = is_monthly_opex(fdf["date"], sessions=cal)
        big_m = (fdf["大单净买"] / 1e6).dropna()
        op_aligned = pd.Series(op_mask.to_numpy(), index=fdf.index).reindex(big_m.index).fillna(False)
        if op_aligned.any():
            opex_abs_list.extend(big_m[op_aligned].abs().tolist())
            opex_signed_list.extend(big_m[op_aligned].tolist())
        if (~op_aligned).any():
            non_opex_abs_list.extend(big_m[~op_aligned].abs().tolist())
            non_opex_signed_list.extend(big_m[~op_aligned].tolist())

        if len(fdf) < 20:
            continue

        roll = rolling_flow_dual(fdf, windows=(20,), sessions=cal)
        fdf["ratio20_all"] = roll["大单20日占成交_全部"].to_numpy()
        fdf["ratio20_ex"] = roll["大单20日占成交_去到期日"].to_numpy()
        fdf["is_opex"] = roll["是否期权到期日"].to_numpy()

        kdf = kdf[[k_date_col, "Open"]].copy()
        kdf["date"] = pd.to_datetime(kdf[k_date_col], errors="coerce").dt.normalize()
        kdf["Open"] = pd.to_numeric(kdf["Open"], errors="coerce")
        kdf = kdf.dropna(subset=["date", "Open"]).drop_duplicates(subset=["date"]).sort_values("date").reset_index(drop=True)
        if len(kdf) < max(horizons) + 2:
            continue

        # Close signal at t -> enter at Open[t+1], exit at Open[t+1+h]
        kdf["entry_date"] = kdf["date"].shift(-1)
        kdf["entry_open"] = kdf["Open"].shift(-1)
        for h in horizons:
            kdf[f"exit_date_{h}"] = kdf["date"].shift(-(1 + h))
            exit_open = kdf["Open"].shift(-(1 + h))
            valid_px = (kdf["entry_open"] > 0) & (exit_open > 0)
            kdf[f"ret_{h}"] = np.where(valid_px, (exit_open / kdf["entry_open"]) * cost_mult - 1.0, np.nan)

        merged = fdf.merge(
            kdf[["date", "entry_date"] + [f"exit_date_{h}" for h in horizons] + [f"ret_{h}" for h in horizons]],
            on="date",
            how="inner",
        )
        merged["ticker"] = ticker
        if merged["ratio20_all"].notna().any() or merged["ratio20_ex"].notna().any():
            eligible += 1
            stock_days_count[ticker] = len(fdf)
            records.append(merged)

    panel = pd.concat(records, ignore_index=True) if records else pd.DataFrame()
    opex_abs_mean = float(np.mean(opex_abs_list)) if opex_abs_list else np.nan
    non_opex_abs_mean = float(np.mean(non_opex_abs_list)) if non_opex_abs_list else np.nan
    meta = {
        "total_flow_files": len(flow_files),
        "matched_kline_files": matched,
        "eligible_stocks_ge20d": eligible,
        "core_stocks_ge200d": sum(1 for v in stock_days_count.values() if v >= 200),
        "total_stock_days_raw": len(opex_abs_list) + len(non_opex_abs_list),
        "opex_mean_abs_M": round(opex_abs_mean, 2) if np.isfinite(opex_abs_mean) else np.nan,
        "non_opex_mean_abs_M": round(non_opex_abs_mean, 2) if np.isfinite(non_opex_abs_mean) else np.nan,
        "opex_abs_ratio": round(opex_abs_mean / non_opex_abs_mean, 2)
        if np.isfinite(opex_abs_mean) and np.isfinite(non_opex_abs_mean) and non_opex_abs_mean > 0
        else np.nan,
        "opex_mean_signed_M": round(float(np.mean(opex_signed_list)), 2) if opex_signed_list else np.nan,
        "non_opex_mean_signed_M": round(float(np.mean(non_opex_signed_list)), 2) if non_opex_signed_list else np.nan,
        "stock_days_count": stock_days_count,
    }
    return panel, meta


def evaluate_quintiles(
    panel: pd.DataFrame,
    *,
    factor_col: str,
    horizon: int,
    split_date: str = DEFAULT_SPLIT,
    min_names_per_day: int = 10,
) -> dict:
    """Run unified quintile backtest for one factor column and holding horizon."""
    ret_col = f"ret_{horizon}"
    exit_col = f"exit_date_{horizon}"
    sub = panel[["date", "ticker", factor_col, ret_col, "entry_date", exit_col]].dropna().copy()
    if sub.empty:
        return {"discovery": {}, "validation": {}, "all_dates": {}}

    # Cross-sectional quintile on each signal date
    counts = sub.groupby("date")["ticker"].transform("count")
    sub = sub.loc[counts >= min_names_per_day].copy()
    if sub.empty:
        return {"discovery": {}, "validation": {}, "all_dates": {}}

    sub["q"] = sub.groupby("date", group_keys=False)[factor_col].apply(assign_quintiles)
    sub = sub.dropna(subset=["q"])
    sub["q"] = sub["q"].astype(int)

    # Daily equal-weighted portfolio return per quintile and universe benchmark
    daily_q = sub.groupby(["date", "q"])[ret_col].mean().unstack("q")
    daily_bench = sub.groupby("date")[ret_col].mean()
    daily_obs = sub.groupby(["date", "q"])[ret_col].count().unstack("q").fillna(0).astype(int)
    daily_dates = sub.groupby("date").agg(entry_date=("entry_date", "first"), exit_date=(exit_col, "first"))

    all_sessions = pd.DatetimeIndex(
        sorted(set(daily_dates.index) | set(daily_dates["entry_date"].dropna()) | set(daily_dates["exit_date"].dropna()))
    )
    disc_mask, val_mask = split_cohorts(
        daily_dates.index, None, pd.Timestamp(split_date),
        sessions=all_sessions, holding_sessions=horizon,
    )
    cohort_sets = {
        "discovery": daily_dates.index[disc_mask],
        "validation": daily_dates.index[val_mask],
        "all_dates": daily_dates.index,
    }

    out: dict[str, dict] = {}
    for name, idx in cohort_sets.items():
        idx = idx.intersection(daily_q.index)
        if len(idx) == 0:
            out[name] = {"days": 0, "total_stock_days": 0, "date_range": [], "quintiles": {}}
            continue
        dq = daily_q.loc[idx]
        db = daily_bench.loc[idx]
        do = daily_obs.loc[idx]
        q_stats: dict[str, dict] = {}
        for q in range(1, 6):
            if q not in dq.columns:
                continue
            r_net = dq[q].dropna()
            r_ex = (dq[q] - db).dropna()
            t_stat, p_val = newey_west_t_p(r_ex, lags=horizon - 1)
            q_stats[f"Q{q}"] = {
                "n_obs": int(do[q].sum()),
                "days": int(len(r_net)),
                "mean_net": round(float(r_net.mean()), 5),
                "mean_excess": round(float(r_ex.mean()), 5),
                "win_excess": round(float((r_ex > 0).mean()), 4),
                "nw_t": round(t_stat, 3) if np.isfinite(t_stat) else np.nan,
                "p": round(p_val, 5) if np.isfinite(p_val) else np.nan,
            }
        if 1 in dq.columns and 5 in dq.columns:
            spread = (dq[5] - dq[1]).dropna()
            t_s, p_s = newey_west_t_p(spread, lags=horizon - 1)
            q_stats["Q5_minus_Q1"] = {
                "n_obs": int(do[1].sum() + do[5].sum()),
                "days": int(len(spread)),
                "mean_spread": round(float(spread.mean()), 5),
                "win_rate": round(float((spread > 0).mean()), 4),
                "nw_t": round(t_s, 3) if np.isfinite(t_s) else np.nan,
                "p": round(p_s, 5) if np.isfinite(p_s) else np.nan,
            }
        out[name] = {
            "days": int(len(idx)),
            "total_stock_days": int(do.values.sum()),
            "date_range": [str(idx.min().date()), str(idx.max().date())],
            "quintiles": q_stats,
        }
    return out


def compute_showcase_table(root: Path = ROOT, tickers: tuple[str, ...] = G1_SHOWCASE) -> list[dict]:
    """Compute the G1 10-stock dual-basis comparison table directly from data/flow/*.csv."""
    cal = load_trading_calendar(root)
    rows: list[dict] = []
    for t in tickers:
        fp = root / "data" / "flow" / f"{t}.csv"
        if not fp.is_file():
            rows.append({"ticker": t, "available": False})
            continue
        df = pd.read_csv(fp)
        dual = flow_windows_dual(df, windows=(1, 5, 20, 60), sessions=cal)
        rows.append({
            "ticker": t,
            "available": True,
            "n_days": len(df),
            "as_of": dual["as_of"],
            "opex_days": dual["opex_days_count"],
            "all": dual["all"],
            "ex_opex": dual["ex_opex"],
        })
    return rows


def run_study(root: Path = ROOT, split_date: str = DEFAULT_SPLIT) -> dict:
    """Run full G2 study (all-market expanding universe + core >=200d constant panel)."""
    panel, meta = build_panel(root)
    results: dict[str, dict] = {"all": {}, "ex_opex": {}}
    for basis, col in (("all", "ratio20_all"), ("ex_opex", "ratio20_ex")):
        for h in HORIZONS:
            results[basis][str(h)] = evaluate_quintiles(panel, factor_col=col, horizon=h, split_date=split_date)

    core_tickers = {t for t, n in meta["stock_days_count"].items() if n >= 200}
    core_panel = panel[panel["ticker"].isin(core_tickers)] if not panel.empty else panel
    core_results: dict[str, dict] = {"all": {}, "ex_opex": {}}
    for basis, col in (("all", "ratio20_all"), ("ex_opex", "ratio20_ex")):
        for h in HORIZONS:
            core_results[basis][str(h)] = evaluate_quintiles(core_panel, factor_col=col, horizon=h, split_date=split_date)

    meta_clean = {k: v for k, v in meta.items() if k != "stock_days_count"}
    return {
        "split_date": split_date,
        "cost_one_way": ONE_WAY_COST,
        "meta": meta_clean,
        "all_market": results,
        "core_panel": core_results,
        "showcase": compute_showcase_table(root),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="G2 全市场资金流期权到期日效应统一回测")
    parser.add_argument("--split", default=DEFAULT_SPLIT, help="发现期/验证期切分日 (默认 2026-07-01)")
    parser.add_argument("--json-out", type=Path, default=None, help="可选：保存结构化 JSON 结果")
    args = parser.parse_args()

    study = run_study(ROOT, split_date=args.split)
    if args.json_out:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(study, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    for basis in ("all", "ex_opex"):
        for h in ("5", "20"):
            disc = study["all_market"][basis][h]["discovery"].get("quintiles", {}).get("Q5_minus_Q1", {})
            val = study["all_market"][basis][h]["validation"].get("quintiles", {}).get("Q5_minus_Q1", {})
            print(
                f"{basis:7s} h={h:2s} | disc={disc.get('mean_spread', np.nan):+.2%} "
                f"(t={disc.get('nw_t', np.nan):.2f}, p={disc.get('p', np.nan):.4f}) | "
                f"val={val.get('mean_spread', np.nan):+.2%} "
                f"(t={val.get('nw_t', np.nan):.2f}, p={val.get('p', np.nan):.4f})"
            )


if __name__ == "__main__":
    main()
