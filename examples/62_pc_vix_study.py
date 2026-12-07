"""预注册的 P/C 与 VIX 家族信号检验；所有新信号均为观察项、0 票。"""
from __future__ import annotations

import argparse
import hashlib
import math
import os
from pathlib import Path
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from quant_lab import backtest_utils as bu  # noqa: E402

SPLIT = pd.Timestamp("2021-01-04")
TEST_START = pd.Timestamp("2016-01-04")
HORIZONS = (5, 20, 60)
ONE_WAY_COST = 0.001
MIN_INFERENTIAL_N = 30
PC_PATH = ROOT / "data/macro/cboe_pc.csv"
VIX_PATH = ROOT / "data/macro/vix_family_long.csv"


def _read_series(path: Path, date_col: str, date_format: str | None = None) -> pd.DataFrame:
    frame = pd.read_csv(path)
    if date_col not in frame:
        raise ValueError(f"{path} 缺少日期列 {date_col}")
    frame[date_col] = pd.to_datetime(frame[date_col], format=date_format, errors="coerce")
    frame = frame.dropna(subset=[date_col]).set_index(date_col).sort_index()
    return frame[~frame.index.duplicated(keep="last")]


def rolling_percentile(series: pd.Series, window: int = 252) -> pd.Series:
    """Trailing empirical percentile including today's close, never future observations."""
    x = pd.to_numeric(series, errors="coerce")

    def rank_last(values: np.ndarray) -> float:
        return float(np.count_nonzero(values <= values[-1]) / len(values))

    return x.rolling(window, min_periods=window).apply(rank_last, raw=True)


def first_of_run(mask: pd.Series) -> pd.Series:
    active = mask.fillna(False).astype(bool)
    return active & ~active.shift(1, fill_value=False)


def build_signals(pc: pd.DataFrame, vix: pd.DataFrame) -> dict[str, pd.Series]:
    signals: dict[str, pd.Series] = {}
    for col in ("总P/C", "股票P/C", "指数P/C"):
        if col not in pc:
            continue
        raw = pd.to_numeric(pc[col], errors="coerce")
        variants = {"原值": raw, "10日均线": raw.rolling(10, min_periods=10).mean()}
        for variant, series in variants.items():
            pct = rolling_percentile(series, 252)
            key = f"{col} {variant}"
            signals[f"{key} 高分位"] = first_of_run(pct.ge(.95))
            signals[f"{key} 低分位"] = first_of_run(pct.le(.05))

    if "SKEW" in vix:
        skew_pct = rolling_percentile(pd.to_numeric(vix["SKEW"], errors="coerce"), 252)
        signals["SKEW 高分位"] = first_of_run(skew_pct.ge(.95))
        signals["SKEW 低分位"] = first_of_run(skew_pct.le(.05))

    if {"VIX", "VIX3M"}.issubset(vix.columns):
        vix3m = pd.to_numeric(vix["VIX3M"], errors="coerce").replace(0, np.nan)
        ratio = pd.to_numeric(vix["VIX"], errors="coerce") / vix3m
        inverted = ratio.ge(1) & ratio.notna()
        signals["VIX/VIX3M 倒挂首日"] = first_of_run(inverted)
        signals["VIX/VIX3M 回落至1以下"] = ratio.shift(1).ge(1) & ratio.lt(1)
    return {name: s.astype(bool) for name, s in signals.items()}


def net_forward_returns(open_prices: pd.Series, horizon: int, cost: float = ONE_WAY_COST) -> pd.Series:
    """At close t, enter next session open and exit at the open H sessions later."""
    op = pd.to_numeric(open_prices, errors="coerce")
    idx = pd.DatetimeIndex(op.index)
    values = np.full(len(op), np.nan)
    prices = op.to_numpy(dtype=float)
    for signal_i in range(len(op)):
        entry_i = signal_i + 1
        exit_i = entry_i + horizon
        if exit_i < len(op) and np.isfinite(prices[entry_i]) and np.isfinite(prices[exit_i]) and prices[entry_i] > 0:
            values[signal_i] = (prices[exit_i] / prices[entry_i]) * (1 - cost) ** 2 - 1
    return pd.Series(values, index=idx, name=f"net_{horizon}")


def _phase_mask(dates: pd.DatetimeIndex, horizon: int, sessions: pd.DatetimeIndex) -> tuple[np.ndarray, np.ndarray]:
    return bu.split_cohorts(dates, None, SPLIT, sessions=sessions, holding_sessions=horizon)


def event_outcomes(signal: pd.Series, asset_open: pd.Series, spy_open: pd.Series,
                   horizon: int) -> pd.DataFrame:
    sessions = pd.DatetimeIndex(asset_open.index)
    sig_dates = pd.DatetimeIndex(signal.index[signal.astype(bool)])
    target = net_forward_returns(asset_open.reindex(sessions), horizon)
    spy = net_forward_returns(spy_open.reindex(sessions), horizon)
    # The outcome series is keyed by signal close date; invalid/incomplete price intervals are discarded.
    frame = pd.DataFrame({"asset": target.reindex(sig_dates), "spy": spy.reindex(sig_dates)}, index=sig_dates)
    frame = frame.dropna(subset=["asset", "spy"])
    discovery, validation = _phase_mask(frame.index, horizon, sessions)
    frame["phase"] = np.select([discovery, validation], ["发现期", "验证期"], default="跨界/不可用")
    frame = frame.loc[frame.phase.ne("跨界/不可用")].copy()
    if frame.empty:
        frame["excess"] = pd.Series(dtype=float)
        return frame

    all_market = net_forward_returns(spy_open.reindex(sessions), horizon).dropna()
    all_dates = pd.DatetimeIndex(all_market.index)
    market_discovery, market_validation = _phase_mask(all_dates, horizon, sessions)
    phase_baseline = {
        "发现期": float(all_market.iloc[np.flatnonzero(market_discovery)].mean()),
        "验证期": float(all_market.iloc[np.flatnonzero(market_validation)].mean()),
    }
    # SPY is assessed as a timing signal against unconditional SPY forward returns;
    # QQQ is assessed against matched, same-period SPY returns.
    if getattr(asset_open, "name", None) == "SPY":
        frame["excess"] = [row.asset - phase_baseline[row.phase] for row in frame.itertuples()]
    else:
        frame["excess"] = frame.asset - frame.spy
    return frame


def _p_two_sided(t_value: float) -> float:
    return math.erfc(abs(t_value) / math.sqrt(2)) if np.isfinite(t_value) else float("nan")


def summarize(frame: pd.DataFrame) -> dict:
    if frame.empty:
        return {"n": 0, "net": np.nan, "net_win": np.nan, "excess": np.nan,
                "win": np.nan, "nw_t": np.nan, "p": np.nan}
    excess = frame["excess"].astype(float)
    if len(excess) < MIN_INFERENTIAL_N:
        return {"n": len(frame), "net": float(frame.asset.mean()),
                "net_win": float((frame.asset > 0).mean()), "excess": float(excess.mean()),
                "win": float((excess > 0).mean()), "nw_t": np.nan, "p": np.nan}
    t_value = bu.newey_west_t(excess, max(0, int(frame.attrs.get("horizon", 1)) - 1))
    return {"n": len(frame), "net": float(frame.asset.mean()), "net_win": float((frame.asset > 0).mean()),
            "excess": float(excess.mean()), "win": float((excess > 0).mean()),
            "nw_t": float(t_value), "p": _p_two_sided(float(t_value))}


def analyze(pc: pd.DataFrame, vix: pd.DataFrame, alpaca: dict[str, pd.DataFrame],
            spliced: dict[str, pd.DataFrame]) -> tuple[pd.DataFrame, pd.DataFrame]:
    signals = build_signals(pc, vix)
    test_rows, historical_rows = [], []
    for ticker in ("SPY", "QQQ"):
        if ticker not in alpaca["Open"] or "SPY" not in alpaca["Open"]:
            raise ValueError(f"Alpaca 面板缺少 {ticker}/SPY 开盘价")
        asset_open = alpaca["Open"][ticker].dropna().loc[TEST_START:]
        spy_open = alpaca["Open"]["SPY"].reindex(asset_open.index).dropna()
        calendar = asset_open.index.intersection(spy_open.index)
        asset_open, spy_open = asset_open.reindex(calendar), spy_open.reindex(calendar)
        for name, sig in signals.items():
            aligned = sig.reindex(calendar, fill_value=False)
            for horizon in HORIZONS:
                out = event_outcomes(aligned, asset_open, spy_open, horizon)
                for phase in ("发现期", "验证期"):
                    part = out.loc[out.phase.eq(phase)].copy()
                    part.attrs["horizon"] = horizon
                    stat = summarize(part)
                    test_rows.append({"信号": name, "标的": ticker, "持有日": horizon, "阶段": phase, **stat,
                                      "passes": bool(stat["p"] < .01) if np.isfinite(stat["p"]) else None,
                                      "正式投票": 0, "状态": "观察"})

        # 2006–2015 has spliced prices, and is descriptive only (not used for inference).
        hist_asset = spliced["Open"].get(ticker)
        hist_spy = spliced["Open"].get("SPY")
        if hist_asset is None or hist_spy is None:
            continue
        calendar = hist_asset.dropna().loc["2006-01-01":"2015-12-31"].index.intersection(
            hist_spy.dropna().loc["2006-01-01":"2015-12-31"].index
        )
        hist_asset, hist_spy = hist_asset.reindex(calendar), hist_spy.reindex(calendar)
        for name, sig in signals.items():
            aligned = sig.reindex(calendar, fill_value=False)
            for horizon in HORIZONS:
                outcomes = event_outcomes(aligned, hist_asset, hist_spy, horizon)
                if outcomes.empty:
                    historical_rows.append({"信号": name, "标的": ticker, "持有日": horizon, "样本": 0,
                                            "均值": np.nan, "胜率": np.nan, "价格来源": "非 Alpaca（拼接，仅描述）"})
                else:
                    historical_rows.append({"信号": name, "标的": ticker, "持有日": horizon, "样本": len(outcomes),
                                            "均值": outcomes.asset.mean(), "胜率": (outcomes.asset > 0).mean(),
                                            "价格来源": "非 Alpaca（拼接，仅描述）"})
    return pd.DataFrame(test_rows), pd.DataFrame(historical_rows)


def _fmt_pct(v) -> str:
    return "—" if pd.isna(v) else f"{v:.2%}"


def stable_validation_count(test: pd.DataFrame) -> int:
    """Count signal/asset/horizon groups with same-signed cohorts and strong validation evidence."""
    required = {"信号", "标的", "持有日", "阶段", "excess", "n", "p"}
    if not required.issubset(test.columns):
        return 0
    count = 0
    for _, group in test.groupby(["信号", "标的", "持有日"], dropna=False):
        disc = group.loc[group["阶段"].eq("发现期")]
        val = group.loc[group["阶段"].eq("验证期")]
        if disc.empty or val.empty:
            continue
        d, v = disc.iloc[0], val.iloc[0]
        same_direction = (d["excess"] > 0 and v["excess"] > 0) or (d["excess"] < 0 and v["excess"] < 0)
        if same_direction and v["n"] >= MIN_INFERENTIAL_N and np.isfinite(v["p"]) and v["p"] < .01:
            count += 1
    return count


def render_report(test: pd.DataFrame, historical: pd.DataFrame, alpaca_meta: dict,
                  spliced_meta: dict, snapshots: dict[str, str], code_revision: str) -> str:
    lines = [
        "# P/C 与 VIX 家族回测",
        "",
        "> 状态：全部新信号均为**观察、0 票**。这份研究不更改正式模型或权重。",
        "",
        "## 预注册口径",
        "",
        "- 输入：`data/macro/cboe_pc.csv`（总/股票/指数 P/C）与 `data/macro/vix_family_long.csv`（VIX、VIX3M、SKEW 等）。",
        "- P/C 与 SKEW 使用包含当日收盘的滚动 252 个有效交易日经验分位数；P/C 同时检验原值和 10 日均线，极值阈值为 ≥95% / ≤5%。",
        "- VIX/VIX3M ≥1 只取每段倒挂首日；另检验从 ≥1 回落至 <1 的首个收盘日。所有连续极值段只留首日。",
        "- Alpaca SIP 价格从 2016-01-04 起；收盘 t 出信号，t+1 开盘入场，持有 5/20/60 个交易日后按开盘价退出；每边成本 0.10%。",
        "- 发现/验证分界为 2021-01-04。以实际入场和退出交易日分组；跨界样本剔除。SPY 超额为该信号收益减同阶段 SPY 无条件远期平均收益；QQQ 超额为同一持有区间 QQQ 减 SPY。胜率按超额收益 >0 计算。",
        f"- 显著性使用 Newey–West t（滞后 H−1）和双侧正态近似 p 值；每阶段样本少于 {MIN_INFERENTIAL_N} 时只报收益与胜率，不计算 t/p。p<0.01 为名义阈值，未做多重检验校正，故不构成晋级依据。",
        "- 2006–2015 使用拼接面板，明确标为非 Alpaca，仅作描述统计，不进入显著性或验证结论。",
        "",
        f"复现信息：代码版本 `{code_revision or '未提供'}`；Alpaca 面板 SHA-256 `{snapshots['alpaca']}`；拼接面板 SHA-256 `{snapshots['spliced']}`。",
        "",
        f"面板元数据：Alpaca source=`{alpaca_meta.get('source')}`, feed=`{alpaca_meta.get('feed')}`, 区间 `{alpaca_meta.get('first_session')}`–`{alpaca_meta.get('last_session')}`；拼接 source=`{spliced_meta.get('source')}`, 区间 `{spliced_meta.get('first_session')}`–`{spliced_meta.get('last_session')}`。",
        "",
        "## Alpaca 样本外检验（2016 起）",
        "",
        "| 信号 | 标的 | 日数 | 阶段 | 样本 | 平均净收益 | 净收益胜率 | 平均超额 | 超额胜率 | NW t | p 值 | p<0.01 | 决策 |",
        "|---|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---|---|",
    ]
    for row in test.itertuples(index=False):
        p_value = "—" if pd.isna(row.p) else f"{row.p:.4g}"
        nw = "—" if pd.isna(row.nw_t) else f"{row.nw_t:.2f}"
        sig_label = "不可评估" if pd.isna(row.p) else ("是" if row.passes else "否")
        lines.append(f"| {row.信号} | {row.标的} | {row.持有日} | {row.阶段} | {row.n} | {_fmt_pct(row.net)} | {_fmt_pct(row.net_win)} | {_fmt_pct(row.excess)} | {_fmt_pct(row.win)} | {nw} | {p_value} | {sig_label} | 观察 / 0票 |")
    lines += ["", "## 2006–2015 描述统计（非 Alpaca）", "",
              "以下收益只用于描述，不属于 Alpaca 样本外证据，也不用于显著性判断。", "",
              "| 信号 | 标的 | 日数 | 样本 | 平均净收益 | 正收益率 | 价格来源 |",
              "|---|---:|---:|---:|---:|---:|---|"]
    for row in historical.itertuples(index=False):
        lines.append(f"| {row.信号} | {row.标的} | {row.持有日} | {row.样本} | {_fmt_pct(row.均值)} | {_fmt_pct(row.胜率)} | {row.价格来源} |")
    stable = stable_validation_count(test)
    lines += ["", "## 结论", "",
              f"发现期与验证期方向一致、且验证期样本 ≥{MIN_INFERENTIAL_N} 并满足 NW p<0.01 的组合：{stable} 个。",
              "全部规则仍为观察项、正式投票 0；名义显著性未作多重检验校正，不能据此入模。", ""]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--alpaca-cache", type=Path, default=Path("data_cache/prices_alpaca.pkl"))
    parser.add_argument("--spliced-cache", type=Path, default=Path("data_cache/prices_spliced.pkl"))
    parser.add_argument("--output", type=Path, default=ROOT / "backtests/PC与VIX家族.md")
    parser.add_argument("--pc", type=Path, default=PC_PATH)
    parser.add_argument("--vix", type=Path, default=VIX_PATH)
    args = parser.parse_args(argv)
    if not args.alpaca_cache.is_file() or not args.spliced_cache.is_file():
        raise SystemExit("缺价格面板；先运行 python scripts/fetch_price_cache.py alpaca spliced")
    alpaca_obj, spliced_obj = pd.read_pickle(args.alpaca_cache), pd.read_pickle(args.spliced_cache)
    alpaca_meta, spliced_meta = alpaca_obj.get("metadata", {}), spliced_obj.get("metadata", {})
    if alpaca_meta.get("source") != "alpaca" or alpaca_meta.get("feed") != "SIP":
        raise ValueError("确认性检验仅接受 source=alpaca 且 feed=SIP 的价格缓存")
    if spliced_meta.get("source") != "alpaca_spliced":
        raise ValueError("2006–2015 描述统计需要 source=alpaca_spliced 拼接价格缓存")
    alpaca_px, spliced_px = alpaca_obj["prices"], spliced_obj["prices"]
    if pd.Timestamp(alpaca_px["Open"].index.min()) < TEST_START:
        raise ValueError("Alpaca 确认性价格面板含有 2016-01-04 之前的数据")
    for meta, px in ((alpaca_meta, alpaca_px), (spliced_meta, spliced_px)):
        meta.setdefault("first_session", str(px["Open"].index.min().date()))
        meta.setdefault("last_session", str(px["Open"].index.max().date()))
    pc = _read_series(args.pc, "日期", "%Y-%m-%d")
    vix = _read_series(args.vix, "DATE", "%Y-%m-%d")
    test, historical = analyze(pc, vix, alpaca_px, spliced_px)
    snapshots = {"alpaca": hashlib.sha256(args.alpaca_cache.read_bytes()).hexdigest(),
                 "spliced": hashlib.sha256(args.spliced_cache.read_bytes()).hexdigest()}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(render_report(test, historical, alpaca_meta, spliced_meta, snapshots,
                                         os.getenv("GITHUB_SHA", "local")), encoding="utf-8")
    print(f"已写入 {args.output}; {len(test)} 条确认性统计，{len(historical)} 条非 Alpaca 描述统计；所有新信号观察/0票。")


if __name__ == "__main__":
    main()
