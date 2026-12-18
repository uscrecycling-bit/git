"""W3Data 风格个股面板（用户 2026-12-05 看了 W3Data 的 TSLA 页面后要求）：每只重点关注股 6 张图。

1. 股价 + 恐惧贪婪：上图收盘价，下图在贪婪（≥75，红）/ 恐惧（≤25，绿）时画柱（自算个股恐惧贪婪，口径和 W3Data MegaFG 不同）
2. 暗池卖空量：FINRA 每日场外卖空量（CNMS，含暗池 / TRF），和过去 365 天平均比——低于平均红、高于平均绿
3. 短期趋势强度（自算代理，W3Data MegaTrend 算法未公开）：(+DI − −DI) × ADX / 10，正绿负红
4. 看涨期权成交量 vs 365 天平均（data/options_hist，Alpaca，2024-02 起）
5. Put/Call 成交比 vs 365 天平均（高于平均绿 = 保护需求多）
6. ATM 隐含波动率（年化 %）vs 365 天平均：高于平均红、低于蓝

输出 reports/w3panel/{代码}.png 和 reports/w3panel/README.md。💭 全部是观察，不进模型；不构成投资建议。
FINRA 数据缓存在 data/finra_short/{代码}.csv（只存这几只的派生日度数），首次补 ~260 个交易日，之后增量。
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
OUT = ROOT / "reports" / "w3panel"
FINRA = ROOT / "data" / "finra_short"
AVG = 365  # 和 W3Data 一样用 365 天（自然日）平均


def focus() -> list[str]:
    f = ROOT / "focus.txt"
    if not f.exists():
        return ["SPY", "QQQ"]
    out = [ln.split("#")[0].strip().upper() for ln in f.read_text(encoding="utf-8").splitlines()]
    return [x for x in out if x and x.replace(".", "").replace("-", "").isalnum()]


def kline(t: str) -> pd.DataFrame | None:
    f = ROOT / "data" / "kline" / f"{t}.csv"
    return pd.read_csv(f, index_col=0, parse_dates=True).sort_index() if f.exists() else None


def _expected_sessions(end: pd.Timestamp, bootstrap_days: int) -> pd.DatetimeIndex:
    """Use the existing Alpaca SPY calendar to define actual market sessions."""
    spy = ROOT / "data" / "kline" / "SPY.csv"
    if spy.is_file():
        prices = pd.read_csv(spy, index_col=0, parse_dates=True)
        dates = pd.DatetimeIndex(prices.index).tz_localize(None).normalize()
        return dates[dates <= end].drop_duplicates().sort_values()[-bootstrap_days:]
    return pd.DatetimeIndex(pd.bdate_range(end=end, periods=bootstrap_days))


def update_finra(tickers: list[str], bootstrap_days: int = 260) -> None:
    """Fill each focus ticker's own missing recent sessions from FINRA CNMS."""
    from quant_lab import popular as pp

    FINRA.mkdir(parents=True, exist_ok=True)
    have = {}
    for t in tickers:
        f = FINRA / f"{t}.csv"
        have[t] = pd.read_csv(f, parse_dates=["date"]) if f.exists() else pd.DataFrame(columns=["date", "short", "total"])
    end = pd.Timestamp.today().normalize()
    sessions = _expected_sessions(end, bootstrap_days)
    starts = {}
    for t in tickers:
        known = pd.DatetimeIndex(pd.to_datetime(have[t]["date"]).dt.normalize()) if len(have[t]) else pd.DatetimeIndex([])
        missing = sessions.difference(known)
        starts[t] = missing.min() if len(missing) else (known.max() + pd.Timedelta(days=1) if len(known) else end)
    days = [d for d in sessions if any(d >= starts[t] and d not in set(pd.to_datetime(have[t]["date"]).dt.normalize())
                                       for t in tickers)]
    if not days:
        return
    new = {t: [] for t in tickers}
    fails = 0
    for d in days:
        active = [t for t in tickers if d >= starts[t] and d not in set(pd.to_datetime(have[t]["date"]).dt.normalize())]
        if not active:
            continue
        df = pp.finra_day(d)
        if df is None:
            fails += 1
            if fails >= 15 and not any(new.values()):  # 连续拿不到（多半没网络）就放弃
                print("[W3面板] FINRA 取不到，跳过暗池更新")
                return
            continue
        sub = df[df["Symbol"].isin(active)]
        for _, r in sub.iterrows():
            new[r["Symbol"]].append({"date": d, "short": r["ShortVolume"], "total": r["TotalVolume"]})
    for t in tickers:
        if new[t]:
            x = pd.concat([have[t], pd.DataFrame(new[t])], ignore_index=True)
            x = x.drop_duplicates("date", keep="last").sort_values("date")
            x.to_csv(FINRA / f"{t}.csv", index=False, date_format="%Y-%m-%d")
    print(f"[W3面板] FINRA 更新 {len(days)} 天")


def fear_greed(d: pd.DataFrame) -> pd.Series:
    from quant_lab import fear_greed as fg

    spy = kline("SPY")
    comp = fg.components(d, None, spy["Close"] if spy is not None else None)
    return fg.score(comp)


def trend_strength(d: pd.DataFrame, n: int = 14) -> pd.Series:
    h, l, c = d["High"], d["Low"], d["Close"]
    up, dn = h.diff(), -l.diff()
    pdm = up.where((up > dn) & (up > 0), 0.0)
    ndm = dn.where((dn > up) & (dn > 0), 0.0)
    tr = pd.concat([h - l, (h - c.shift()).abs(), (l - c.shift()).abs()], axis=1).max(axis=1)
    atr = tr.ewm(alpha=1 / n, adjust=False).mean()
    pdi = 100 * pdm.ewm(alpha=1 / n, adjust=False).mean() / atr
    ndi = 100 * ndm.ewm(alpha=1 / n, adjust=False).mean() / atr
    dx = 100 * (pdi - ndi).abs() / (pdi + ndi).replace(0, np.nan)
    adx = dx.ewm(alpha=1 / n, adjust=False).mean()
    return (pdi - ndi) * adx / 10


def avg365(s: pd.Series) -> float:
    s = s.dropna()
    return float(s[s.index >= s.index.max() - pd.Timedelta(days=AVG)].mean()) if len(s) else np.nan


def _bars_vs_avg(ax, s: pd.Series, title: str, fmt, up_color="#3f9a3f", down_color="#d9434e"):
    s = s.dropna().tail(60)
    if s.empty:
        ax.text(0.5, 0.5, "暂无数据（回补中）", ha="center", va="center", transform=ax.transAxes, color="#888")
        ax.set_title(title, loc="left", fontsize=11)
        ax.set_xticks([])
        ax.set_yticks([])
        return
    avg = avg365(s if len(s) else s)
    x = range(len(s))
    ax.bar(x, s.values - avg, bottom=avg, color=[up_color if v >= avg else down_color for v in s.values], width=0.8)
    ax.axhline(avg, color="#999", lw=0.8)
    ax.set_title(f"{title}   {s.index[-1]:%y-%m-%d}  {fmt(s.iloc[-1])}   AVG={fmt(avg)}（365 天）", loc="left", fontsize=11)
    ax.set_xticks([])
    ax.grid(alpha=0.25)


def draw(t: str) -> Path | None:
    from full_report import _plt

    d = kline(t)
    if d is None or len(d) < 260:
        return None
    plt = _plt()
    fig, ax = plt.subplots(7, 1, figsize=(9, 20), gridspec_kw={"height_ratios": [1.6, 1, 1.3, 1.3, 1.3, 1.3, 1.3]})
    tail = d.tail(60)
    # 1 股价 + 恐惧贪婪
    ax[0].plot(range(len(tail)), tail["Close"].values, color="#222", lw=1.4)
    ax[0].set_title(f"{t} 股价 + 恐惧贪婪   {tail.index[-1]:%y-%m-%d}  {tail['Close'].iloc[-1]:.2f}", loc="left", fontsize=11)
    ax[0].set_xticks([])
    ax[0].grid(alpha=0.25)
    fg = fear_greed(d).reindex(tail.index)
    hot = fg.where((fg >= 75) | (fg <= 25))
    ax[1].bar(range(len(tail)), (hot - 50).fillna(0).values, color=["#d9434e" if v >= 75 else "#3f9a3f" for v in hot.fillna(50).values], width=0.8)
    ax[1].axhline(0, color="#999", lw=0.8)
    if not hot.notna().any():
        ax[1].set_yticks([])
        ax[1].text(0.5, 0.5, "近 60 天没有极度贪婪 / 恐惧", ha="center", va="center", transform=ax[1].transAxes, color="#888")
    last_fg = fg.dropna().iloc[-1] if fg.notna().any() else np.nan
    ax[1].set_title(f"恐惧贪婪（自算，红 = 贪婪 ≥75，绿 = 恐惧 ≤25）  今天 {last_fg:.0f}", loc="left", fontsize=10)
    ax[1].set_xticks([])
    ax[1].grid(alpha=0.25)
    # 2 暗池卖空量（低于平均红、高于平均绿，和 W3Data 一样）
    f = FINRA / f"{t}.csv"
    sv = pd.read_csv(f, parse_dates=["date"]).set_index("date")["short"] if f.exists() else pd.Series(dtype=float)
    _bars_vs_avg(ax[2], sv, "暗池卖空量（FINRA 场外）", lambda v: f"{v / 1e6:.1f}M")
    # 3 短期趋势强度
    ts = trend_strength(d).reindex(tail.index)
    ax[3].bar(range(len(tail)), ts.fillna(0).values, color=["#3f9a3f" if v >= 0 else "#d9434e" for v in ts.fillna(0).values], width=0.8)
    ax[3].axhline(0, color="#999", lw=0.8)
    ax[3].set_title(f"短期趋势强度（自算代理：DI 差 × ADX）  今天 {ts.iloc[-1]:+.0f}", loc="left", fontsize=11)
    ax[3].set_xticks([])
    ax[3].grid(alpha=0.25)
    # 4–6 期权
    of = ROOT / "data" / "options_full" / f"{t}.csv"  # 全量口径优先（接近 W3Data），没有再用近价口径
    if not of.is_file():
        of = ROOT / "data" / "options_hist" / f"{t}.csv"
    o = pd.read_csv(of, parse_dates=["日期"]).set_index("日期").sort_index() if of.exists() else pd.DataFrame()
    _bars_vs_avg(ax[4], o["看涨成交"] if "看涨成交" in o else pd.Series(dtype=float), "看涨期权成交量", lambda v: f"{v / 1e6:.2f}M" if v >= 1e6 else f"{v / 1e3:.0f}K")
    _bars_vs_avg(ax[5], o["PC成交"] if "PC成交" in o else pd.Series(dtype=float), "Put/Call 成交比", lambda v: f"{v:.2f}")
    iv = (o["ATM_IV"] * 100).dropna().tail(250) if "ATM_IV" in o else pd.Series(dtype=float)
    if iv.empty:
        ax[6].text(0.5, 0.5, "暂无数据（回补中）", ha="center", va="center", transform=ax[6].transAxes, color="#888")
        ax[6].set_title("期权隐含波动率（ATM）", loc="left", fontsize=11)
        ax[6].set_xticks([])
        ax[6].set_yticks([])
    else:
        a = avg365(iv)
        xs = np.arange(len(iv))
        ax[6].plot(xs, iv.values, color="#2b55d6", lw=1)
        ax[6].plot(xs, iv.where(iv >= a).values, color="#d9434e", lw=1.2)
        ax[6].axhline(a, color="#999", lw=0.8)
        ax[6].set_title(f"期权隐含波动率（ATM，红 = 高于平均）  {iv.index[-1]:%y-%m-%d}  {iv.iloc[-1]:.1f}  AVG={a:.1f}", loc="left", fontsize=11)
        ax[6].set_xticks([])
        ax[6].grid(alpha=0.25)
    fig.suptitle(f"{t} · W3 风格面板（近 60 个交易日）· 观察，不构成投资建议", fontsize=13, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.98))
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / f"{t}.png"
    fig.savefig(path, dpi=90)
    plt.close(fig)
    return path


def main(argv: list[str]) -> int:
    tickers = [a.upper() for a in argv if not a.startswith("--")] or focus()
    if "--no-fetch" not in argv:
        try:
            update_finra(tickers)
        except Exception as e:  # noqa: BLE001
            print("[W3面板] FINRA 更新失败：", type(e).__name__)
    made = [p for t in tickers if (p := draw(t))]
    lines = ["# W3 风格个股面板", "", "每个交易日收盘后更新。仿 W3Data 个股页：恐惧贪婪、暗池卖空、短期趋势、看涨期权量、Put/Call、隐含波动率。💭 观察，不构成投资建议。", ""]
    lines += [f"- [{p.stem}]({p.name})" for p in made]
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "README.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"[W3面板] 画了 {len(made)} 只：{', '.join(p.stem for p in made)}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))

