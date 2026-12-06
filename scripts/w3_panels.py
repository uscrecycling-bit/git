"""W3Data 式六宫格面板（用户 2026-12-06：“报告必出这个给我”）。全部用我们自己的数据画，不抓 W3Data 网站。

1. 恐惧贪婪：股价（线）+ 个股恐惧贪婪 v3（柱，50 为中线）
2. 暗池 / 场外卖空量：FINRA 每日场外卖空量，和 365 日均值比（高于均值绿、低于红）
3. 短线主力趋势：每日大单净买（data/flow，绿买红卖）
4. 期权看涨成交量：和 365 日均值比
5. 期权 Put/Call 比：和 365 日均值比（高于均值 = 偏恐慌）
6. 期权隐含波动率（ATM IV）：和 365 日均值比（红 = 高于均值）
缺数据的格子写“暂无数据”，不补造。只用 t 日收盘及以前的数据。不构成投资建议。
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
N = 60  # 显示最近 60 个交易日


def _plt():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams["font.sans-serif"] = ["WenQuanYi Micro Hei", "WenQuanYi Zen Hei", "Noto Sans CJK SC", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False
    return plt


def _csv(p: Path, date_col: str):
    if not p.is_file():
        return None
    x = pd.read_csv(p, parse_dates=[date_col]).set_index(date_col).sort_index()
    return x[~x.index.duplicated(keep="last")]


def finra_short(t: str):
    """先找 data/finra_short/<t>.csv，再找 data_cache/finra_short.parquet（Release 全市场版）。"""
    x = _csv(ROOT / "data/finra_short" / f"{t}.csv", "date")
    if x is not None and len(x):
        return x["short"]
    pq = ROOT / "data_cache" / "finra_short.parquet"
    if pq.is_file():
        y = pd.read_parquet(pq, filters=[("ticker", "==", t)])
        if len(y):
            dcol = "date" if "date" in y else y.columns[0]
            s = y.set_index(pd.to_datetime(y[dcol])).sort_index()
            col = "short" if "short" in s else ("short_volume" if "short_volume" in s else None)
            if col:
                return s[col]
    return None


def panel_data(t: str, d: pd.DataFrame, fg_curve: pd.Series | None) -> dict:
    """返回六格数据（每格 Series 或 None）及 365 日均值。"""
    end = d.index[-1]
    out = {"price": d["Close"], "fg": fg_curve}
    fs = finra_short(t)
    out["short"] = fs[fs.index <= end] if fs is not None else None
    fl = _csv(ROOT / "data/flow" / f"{t}.csv", "日期")
    out["flow"] = (fl["大单净买"] / 1e6)[fl.index <= end] if fl is not None and "大单净买" in fl else None
    # 期权：优先全量口径 data/options_full（全部行权价、0–60 天到期，接近 W3Data），没有再用近价口径 options_hist
    oh = _csv(ROOT / "data/options_full" / f"{t}.csv", "日期")
    if oh is None or oh.empty:
        oh = _csv(ROOT / "data/options_hist" / f"{t}.csv", "日期")
    if oh is not None:
        oh = oh[oh.index <= end]
        out["call"], out["pc"], out["iv"] = oh.get("看涨成交"), oh.get("PC成交"), oh.get("ATM_IV") * 100 if "ATM_IV" in oh else None
    else:
        out["call"] = out["pc"] = out["iv"] = None
    return out


def _vs_avg(ax, s: pd.Series | None, title: str, fmt: str, avg_days: int = 365, line: bool = False):
    if s is None or s.dropna().empty:
        ax.set_title(title, fontsize=10)
        ax.text(.5, .5, "暂无数据", ha="center", va="center", transform=ax.transAxes, color="#888")
        ax.set_xticks([]); ax.set_yticks([])
        return None
    s = s.dropna()
    cut = s.index[-1] - pd.Timedelta(days=avg_days)
    avg = float(s[s.index > cut].mean())
    v = s.tail(N)
    x = np.arange(len(v))
    if line:
        ax.plot(x, v.values, color="#888", lw=0.8)
        ax.scatter(x, v.values, c=np.where(v.values >= avg, "#d9534f", "#2f6fdb"), s=8, zorder=3)
    else:
        ax.bar(x, v.values - avg, bottom=avg, color=np.where(v.values >= avg, "#3c9a3c", "#d9534f"), width=0.8)
    ax.axhline(avg, color="#999", lw=0.8, ls="--")
    last = v.iloc[-1]
    ax.set_title(f"{title}　{v.index[-1]:%m-%d} {fmt.format(last)}（365 日均 {fmt.format(avg)}）", fontsize=9)
    ax.set_xticks([0, len(v) - 1]); ax.set_xticklabels([f"{v.index[0]:%m-%d}", f"{v.index[-1]:%m-%d}"], fontsize=7)
    ax.tick_params(axis="y", labelsize=7)
    from matplotlib.ticker import FuncFormatter  # noqa: PLC0415
    ax.yaxis.set_major_formatter(FuncFormatter(lambda y, _: f"{y / 1e6:.1f}M" if abs(y) >= 1e6 else f"{y / 1e3:.0f}K" if abs(y) >= 1e4 else f"{y:g}"))
    return {"最新": float(last), "均值": avg, "高于均值": bool(last >= avg)}


def draw(t: str, d: pd.DataFrame, fg_curve: pd.Series | None, path: Path) -> dict:
    plt = _plt()
    p = panel_data(t, d, fg_curve)
    fig, axs = plt.subplots(3, 2, figsize=(10, 9))
    summary = {}
    # 1 恐惧贪婪 + 股价
    ax = axs[0, 0]
    px = p["price"].tail(N)
    x = np.arange(len(px))
    if p["fg"] is not None and p["fg"].dropna().size:
        fgv = p["fg"].reindex(px.index)
        ax2 = ax.twinx()
        ax2.bar(x, fgv.values - 50, bottom=50, color=np.where(fgv.values >= 50, "#3c9a3c", "#d9534f"), alpha=.35, width=.8)
        ax2.set_ylim(0, 100); ax2.axhline(50, color="#bbb", lw=.6); ax2.tick_params(labelsize=7)
        last_fg = float(fgv.dropna().iloc[-1]) if fgv.notna().any() else np.nan
        summary["恐惧贪婪"] = {"最新": last_fg}
    else:
        last_fg = np.nan
    ax.plot(x, px.values, color="black", lw=1.2, zorder=5)
    ax.set_zorder(ax.get_zorder() + 1); ax.patch.set_visible(False)
    ax.set_title(f"恐惧贪婪 + 股价　{px.index[-1]:%m-%d} 收 {px.iloc[-1]:.2f}，恐贪 {last_fg:.0f}", fontsize=9)
    ax.set_xticks([0, len(px) - 1]); ax.set_xticklabels([f"{px.index[0]:%m-%d}", f"{px.index[-1]:%m-%d}"], fontsize=7)
    ax.tick_params(axis="y", labelsize=7)
    summary["场外卖空量"] = _vs_avg(axs[0, 1], p["short"], "场外 / 暗池卖空量", "{:,.0f}")
    # 3 短线主力趋势（大单净买）
    ax = axs[1, 0]
    fl = p["flow"]
    if fl is not None and fl.dropna().size:
        v = fl.dropna().tail(N)
        ax.bar(np.arange(len(v)), v.values, color=np.where(v.values >= 0, "#3c9a3c", "#d9534f"), width=.8)
        ax.axhline(0, color="#999", lw=.8)
        s5 = float(v.tail(5).sum())
        ax.set_title(f"短线主力（大单净买，百万美元）　{v.index[-1]:%m-%d} {v.iloc[-1]:+.0f}，5 日 {s5:+.0f}", fontsize=9)
        ax.set_xticks([0, len(v) - 1]); ax.set_xticklabels([f"{v.index[0]:%m-%d}", f"{v.index[-1]:%m-%d}"], fontsize=7)
        ax.tick_params(axis="y", labelsize=7)
        summary["短线主力"] = {"最新": float(v.iloc[-1]), "5日合计": s5}
    else:
        ax.set_title("短线主力（大单净买）", fontsize=9); ax.text(.5, .5, "暂无数据", ha="center", va="center", transform=ax.transAxes, color="#888")
        ax.set_xticks([]); ax.set_yticks([])
    summary["看涨成交"] = _vs_avg(axs[1, 1], p["call"], "期权看涨成交量", "{:,.0f}")
    summary["PutCall"] = _vs_avg(axs[2, 0], p["pc"], "期权 Put/Call 比", "{:.2f}")
    summary["IV"] = _vs_avg(axs[2, 1], p["iv"], "期权隐含波动率 IV", "{:.1f}", line=True)
    fig.suptitle(f"{t} · 六宫格（我们的数据：Alpaca、FINRA、期权历史）", fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, .96))
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return summary


def read_lines(summary: dict) -> list[str]:
    """六格的一句话读法（💭 观察）。"""
    L = []
    fgv = (summary.get("恐惧贪婪") or {}).get("最新")
    if fgv is not None and fgv == fgv:
        L.append(f"- 恐惧贪婪 {fgv:.0f}：" + ("极度恐慌" if fgv < 20 else "恐慌" if fgv < 40 else "中性" if fgv <= 60 else "贪婪" if fgv <= 80 else "极度贪婪"))
    s = summary.get("场外卖空量")
    if s:
        L.append(f"- 场外卖空量{'高于' if s['高于均值'] else '低于'} 365 日均值（{s['最新'] / s['均值'] - 1:+.0%}）：" + ("空方活跃" if s["高于均值"] else "卖空压力减轻"))
    f = summary.get("短线主力")
    if f:
        L.append(f"- 短线主力 5 日大单净买 {f['5日合计']:+.0f} 百万美元：" + ("流入" if f["5日合计"] > 0 else "流出"))
    c = summary.get("看涨成交")
    if c:
        L.append(f"- 看涨成交量{'高于' if c['高于均值'] else '低于'}均值（{c['最新'] / c['均值'] - 1:+.0%}）：" + ("追涨热度高" if c["高于均值"] else "追涨热度低"))
    p = summary.get("PutCall")
    if p:
        L.append(f"- Put/Call {p['最新']:.2f}（均值 {p['均值']:.2f}）：" + ("偏恐慌 / 买保护多" if p["高于均值"] else "偏乐观"))
    v = summary.get("IV")
    if v:
        L.append(f"- IV {v['最新']:.0f}（均值 {v['均值']:.0f}）：" + ("期权偏贵，市场预期大波动" if v["高于均值"] else "期权偏便宜，市场平静"))
    return L


if __name__ == "__main__":  # 本地试画：python scripts/w3_panels.py TSLA
    sys.path.insert(0, str(ROOT))
    from quant_lab import fear_greed as fg

    t = sys.argv[1] if len(sys.argv) > 1 else "TSLA"
    d = pd.read_csv(ROOT / "data/kline" / f"{t}.csv", index_col=0, parse_dates=True)
    spy = pd.read_csv(ROOT / "data/kline/SPY.csv", index_col=0, parse_dates=True)["Close"]
    curve = fg.score(fg.components(d, benchmark=spy))
    out = Path(sys.argv[2]) if len(sys.argv) > 2 else Path(f"/tmp/{t}_六宫格.png")
    sm = draw(t, d, curve, out)
    print(out)
    print("\n".join(read_lines(sm)))
