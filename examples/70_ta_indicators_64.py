"""#64 五个预注册技术指标事件的统一回测。

规则冻结，不调参。时点标普成分（含后来退市）、收盘信号、次日开盘入场、
单边 0.10%、持有 5/20 日、同池等权超额、发现期 / 验证期按退出日隔离、
Newey–West t、研究段截到封存段 2025-07-01 之前。不构成投资建议。
"""
from __future__ import annotations

import hashlib
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from quant_lab import pro_model as pm  # noqa: E402
from quant_lab.research_protocol import SEAL_START, check_window  # noqa: E402
from quant_lab.sp500_members import parse_snapshots  # noqa: E402
from quant_lab.ta_indicators_64 import (  # noqa: E402
    COST, HORIZONS, SIGNAL_NAMES, SPLIT, daily_excess, forward_open_returns,
    indicator_panels, member_mask, nonoverlap_stats, period_mask,
    pit_coverage, rank_ic_summary, signal_masks, summarize_period, verdict,
)

SCORE_FOR_IC = {
    "ADX多头": "ADX14",
    "随机超卖金叉": "STOCH_K",
    "EMA21回踩": "EMA21",
    "OBV斜率前20%": "OBV_SLOPE20",
    "近52周高点": "FROM_52W_HIGH",
}


def _members() -> pd.DataFrame:
    cache = os.getenv("MEMBERS_CACHE", str(ROOT / "data_cache" / "sp500_members.csv"))
    if cache and os.path.exists(cache):
        d = parse_snapshots(Path(cache).read_bytes())
        return d[["date", "set"]].set_index("date")
    import importlib.util
    spec = importlib.util.spec_from_file_location("he", ROOT / "examples" / "18_honest_eval.py")
    he = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(he)
    return he.load_members()


def _pct(x) -> str:
    return "—" if not np.isfinite(x) else f"{x:+.2%}"


def _num(x, nd=2) -> str:
    return "—" if not np.isfinite(x) else f"{x:.{nd}f}"


def main():
    os.environ.setdefault("PRICE_SOURCE", "alpaca")
    cache = ROOT / "data_cache" / "prices_alpaca.pkl"
    if cache.exists():
        os.environ.setdefault("PRICE_CACHE", str(cache))
    members = _members()
    members = members.loc["2015-01-01":]
    uni = sorted(set().union(*members["set"]))
    px = pm.download_prices(uni, "2016-01-01")
    need = ("Open", "High", "Low", "Close", "Volume")
    missing = [k for k in need if k not in px]
    if missing:
        raise SystemExit(f"价格面板缺字段 {missing}")
    close = px["Close"]
    sessions = pd.DatetimeIndex(close.index)
    sessions = sessions[sessions < SEAL_START]
    cols = [t for t in uni if t in close.columns]
    panels = {k: px[k].reindex(index=sessions, columns=cols) for k in need}
    pool = member_mask(members, sessions, cols) & panels["Close"].notna()
    check_window(sessions.max())

    ind = indicator_panels(panels["High"], panels["Low"], panels["Close"], panels["Volume"])
    signals = signal_masks(ind, panels["Close"], pool)
    cover = pit_coverage(members, sessions, panels["Close"])
    missing = sorted(set(uni) - set(cols))

    sha = ""
    cache_path = os.getenv("PRICE_CACHE")
    if cache_path and os.path.exists(cache_path):
        h = hashlib.sha256()
        with open(cache_path, "rb") as f:
            for block in iter(lambda: f.read(1 << 20), b""):
                h.update(block)
        sha = h.hexdigest()

    L = [
        "# #64 五个预注册技术指标事件",
        "",
        "口径：PIT 标普 500（含退市）；收盘信号 → 次日开盘入场 → 持有 5/20 个交易日后开盘退出；"
        "单边 0.10%；同池等权超额；发现期退出日 < 2021-01-01，验证期入场日 ≥ 2021-01-01；"
        f"研究数据截到封存段 {SEAL_START.date()} 之前。规则与 2026-12-05 登记一致，不调参。",
        f"价格：Alpaca SIP 缓存；成分覆盖中位数 {cover.median():.1%}，"
        f"最低 {cover.min():.1%}；样本 {sessions.min().date()} → {sessions.max().date()}，"
        f"有价格 {len(cols)}/{len(uni)} 只"
        + (f"，缺 {len(missing)} 只（{', '.join(missing[:8])}{' …' if len(missing) > 8 else ''}）。" if missing else "。")
        + (f"价格快照 SHA-256 {sha[:16]}…" if sha else ""),
        "状态：全部先标观察 / 0 票。另一名 AI 复查前不晋级。不构成投资建议。",
        "",
        "| 信号 | 持有 | 发现 n | 发现超额 | 发现 NW-t | 发现 p | 验证 n | 验证超额 | 验证 NW-t | 验证 p | 验证胜率 | 结论 |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    details = []
    ic_lines = [
        "",
        "## 连续分数 Rank IC（辅助，不是预注册主检验）",
        "",
        "| 分数 | 持有 | 发现 IC | 发现 ICIR | 发现 t | 验证 IC | 验证 ICIR | 验证 t | 验证 n |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    paper_lines = [
        "",
        "## 非重叠纸面（每 H 日取一次信号组）",
        "",
        "| 信号 | 持有 | 阶段 | n | 年化 | 夏普 | 最大回撤 | 超额年化 |",
        "|---|---|---|---:|---:|---:|---:|---:|",
    ]

    for horizon in HORIZONS:
        fwd = forward_open_returns(panels["Open"], panels["Close"], horizon, COST)
        disc_m, val_m = period_mask(sessions, sessions, horizon)
        for name in SIGNAL_NAMES:
            daily = daily_excess(signals[name], fwd, pool)
            disc = summarize_period(daily.loc[disc_m, "excess"], horizon)
            val = summarize_period(daily.loc[val_m, "excess"], horizon)
            verd = verdict(disc, val)
            L.append(
                f"| {name} | {horizon}日 | {disc['n']} | {_pct(disc['mean'])} | {_num(disc['nw_t'])} | "
                f"{_num(disc['p'], 4)} | {val['n']} | {_pct(val['mean'])} | {_num(val['nw_t'])} | "
                f"{_num(val['p'], 4)} | {_pct(val['hit'])} | {verd} |"
            )
            ev_d = int(daily.loc[disc_m, "n_signal"].fillna(0).sum())
            ev_v = int(daily.loc[val_m, "n_signal"].fillna(0).sum())
            details.append(
                f"- {name} {horizon}日：发现事件 {ev_d}，验证事件 {ev_v}；"
                f"发现信号日均 {daily.loc[disc_m, 'n_signal'].mean():.1f} 只，"
                f"验证 {daily.loc[val_m, 'n_signal'].mean():.1f} 只。"
            )
            for lab, mask in (("发现", disc_m), ("验证", val_m)):
                st = nonoverlap_stats(daily, sessions, horizon, mask)
                paper_lines.append(
                    f"| {name} | {horizon}日 | {lab} | {st['n']} | {_pct(st['ann'])} | "
                    f"{_num(st['sharpe'])} | {_pct(st['maxdd'])} | {_pct(st['excess_ann'])} |"
                )
            score = ind[SCORE_FOR_IC[name]]
            if name == "EMA21回踩":
                score = -(panels["Close"] / ind["EMA21"] - 1).abs()
            ic_d = rank_ic_summary(score.loc[disc_m], fwd.loc[disc_m], pool.loc[disc_m], horizon)
            ic_v = rank_ic_summary(score.loc[val_m], fwd.loc[val_m], pool.loc[val_m], horizon)
            ic_lines.append(
                f"| {SCORE_FOR_IC[name]} | {horizon}日 | {_num(ic_d['mean'], 4)} | {_num(ic_d['icir'])} | "
                f"{_num(ic_d['nw_t'])} | {_num(ic_v['mean'], 4)} | {_num(ic_v['icir'])} | "
                f"{_num(ic_v['nw_t'])} | {ic_v['n']} |"
            )

    L += ["", "## 样本与覆盖", ""] + details
    L += paper_lines + ic_lines
    L += [
        "",
        "判定：两段同向、验证期超额为正、NW-t ≥ 2 且 p < 0.01，再加另一名 AI 复查，才可考虑晋级。"
        "未过线的保持观察或标无效，0 票。不构成投资建议。",
    ]
    text = "\n".join(L) + "\n"
    out = ROOT / "backtests" / "results" / "70_ta_indicators_64.txt"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
