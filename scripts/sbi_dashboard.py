"""幸运模型 · 大盘恐惧贪婪图 + 个股仪表盘（用户 2026-12-06：“我们也设立这个在幸运模型”“添加进入模型”）。

1. reports/sbi/大盘恐惧贪婪.png：上图 SPY 一年 K 线；下图贪婪分（红，向上）/ 恐惧分（绿，向下），
   只在偏离中性时画柱（≥60 贪婪、≤40 恐惧），仿 W3Data Market MegaFG。数据 data/fear_greed/history_market.csv（我们自算）。
2. 在 shared/幸运模型.md 末尾追加两节：大盘恐惧贪婪、个股仪表盘（focus.txt 每只一张六宫格 reports/w3panel/<代码>.png + 六句读法）。
💭 观察，不构成投资建议。须在 sbi_report.py、w3_panel.py 之后运行。
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
OUT = ROOT / "reports" / "sbi" / "大盘恐惧贪婪.png"
MD = ROOT / "shared" / "幸运模型.md"


def market_fg_chart() -> tuple[pd.Timestamp, float] | None:
    import w3_panels  # noqa: PLC0415

    plt = w3_panels._plt()
    k = pd.read_csv(ROOT / "data/kline/SPY.csv", index_col=0, parse_dates=True).tail(252)
    fg = pd.read_csv(ROOT / "data/fear_greed/history_market.csv", parse_dates=["date"]).set_index("date")["score"]
    fg = fg.reindex(k.index)
    if fg.dropna().empty:
        return None
    x = np.arange(len(k))
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(11, 7), sharex=True, gridspec_kw={"height_ratios": [2.2, 1]})
    up = k["Close"] >= k["Open"]
    a1.vlines(x, k["Low"], k["High"], color=np.where(up, "#3c9a3c", "#d9534f"), lw=.7)
    a1.bar(x, (k["Close"] - k["Open"]).abs().clip(lower=k["Close"] * 1e-4), bottom=np.minimum(k["Open"], k["Close"]),
           color=np.where(up, "#3c9a3c", "#d9534f"), width=.7)
    chg = k["Close"].iloc[-1] / k["Close"].iloc[-2] - 1
    a1.set_title(f"大盘恐惧贪婪（仿 W3Data Market MegaFG，我们自算）　{k.index[-1]:%Y-%m-%d} SPY {k['Close'].iloc[-1]:.2f}（{chg:+.2%}）", fontsize=10)
    g = (fg - 50).where(fg >= 60, 0).fillna(0)
    f = (fg - 50).where(fg <= 40, 0).fillna(0)
    a2.bar(x, g.values, color="#d9534f", width=.8, label="贪婪分（≥60）")
    a2.bar(x, f.values, color="#3c9a3c", width=.8, label="恐惧分（≤40）")
    a2.axhline(0, color="#999", lw=.6)
    last = float(fg.dropna().iloc[-1])
    a2.set_title(f"贪婪分 {max(last - 50, 0) if last >= 60 else 0:.0f}　恐惧分 {min(last - 50, 0) if last <= 40 else 0:.0f}（今日恐贪 {last:.0f}）", fontsize=9)
    a2.legend(fontsize=8, loc="upper left")
    ticks = list(range(0, len(k), 21))
    a2.set_xticks(ticks); a2.set_xticklabels([f"{k.index[i]:%y-%m}" for i in ticks], fontsize=7)
    for a in (a1, a2):
        a.tick_params(axis="y", labelsize=7)
    fig.tight_layout()
    OUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT, dpi=110)
    plt.close(fig)
    return fg.dropna().index[-1], last


def stock_dashboards() -> list[str]:
    import w3_panels  # noqa: PLC0415
    from quant_lab import fear_greed as fg  # noqa: PLC0415

    f = ROOT / "focus.txt"
    tick = [x.strip() for x in f.read_text(encoding="utf-8").splitlines() if x.strip() and not x.startswith("#")] if f.is_file() else []
    spy = pd.read_csv(ROOT / "data/kline/SPY.csv", index_col=0, parse_dates=True)["Close"]
    L = []
    tmp = ROOT / "reports" / "sbi" / "_tmp.png"
    for t in dict.fromkeys(tick):
        kp = ROOT / "data/kline" / f"{t}.csv"
        if not kp.is_file():
            continue
        d = pd.read_csv(kp, index_col=0, parse_dates=True)
        try:
            curve = fg.score(fg.components(d, benchmark=spy))
            sm = w3_panels.draw(t, d, curve, tmp)
            lines = w3_panels.read_lines(sm)
        except Exception as exc:  # noqa: BLE001
            lines = [f"- 读数失败：{type(exc).__name__}"]
        img = ROOT / "reports" / "w3panel" / f"{t}.png"
        L += [f"### {t}", ""]
        if img.is_file():
            L += [f"![{t} 个股仪表盘](../reports/w3panel/{t}.png)", ""]
        L += lines + [""]
    tmp.unlink(missing_ok=True)
    return L


def fg_signals() -> list[str]:
    """个股恐惧贪婪 SQRC-FG 的信号（用户 2026-12-06：“幸运模型更多是给你一些信号”）。图在 Stock Dashboard 第 1 页；
    这里只给信号：关注股的总分、分档、5 日变化、巴菲特信号；有信号的写入 data/signals/SQRC-FG.csv（观察，0 票）。"""
    import stock_dashboard as sd  # noqa: PLC0415

    f = ROOT / "focus.txt"
    tick = [x.split("#")[0].strip().upper() for x in f.read_text(encoding="utf-8").splitlines() if x.split("#")[0].strip()] if f.is_file() else []
    L = ["| 股票 | 分数 | 分档 | 5 日变化 | 巴菲特信号 |", "|---|---:|---|---:|---|"]
    rows = []
    for t in dict.fromkeys(tick):
        kp = ROOT / "data/kline" / f"{t}.csv"
        if not kp.is_file():
            continue
        try:
            s = sd.buffett_fg(pd.read_csv(kp, index_col=0, parse_dates=True), t).dropna()
        except Exception:  # noqa: BLE001
            continue
        if s.empty:
            continue
        x, ch, sig = s.iloc[-1], (s.iloc[-1] - s.iloc[-6]) if len(s) > 5 else float("nan"), sd.fg_signal(s)
        L.append(f"| {t} | {x:.1f} | {sd._lvl(x)} | {ch:+.1f} | {sig or '—'} |")
        if sig.startswith("该"):
            rows.append({"日期": f"{s.index[-1]:%Y-%m-%d}", "代码": t, "方向": "多" if sig.startswith("该贪婪") else "空",
                         "强度": round(abs(x - 50) * 2), "止损": "", "模型": "SQRC-FG", "状态": "观察"})
    if rows:
        out = ROOT / "data" / "signals" / "SQRC-FG.csv"
        new = pd.DataFrame(rows)
        if out.is_file():
            old = pd.read_csv(out, dtype=str)
            new = pd.concat([old, new.astype(str)]).drop_duplicates(["日期", "代码"], keep="last")
        new.to_csv(out, index=False)
    return L + ["", "≤25 极度恐惧且 3 天回升 ≥5 → 该贪婪；≥75 极度贪婪 → 该恐惧。详细图见 Stock Dashboard 第 1 页。💭 观察，未验证。", ""]


def main() -> int:
    r = market_fg_chart()
    add = ["", "## 大盘恐惧贪婪（MegaFG 式，已作为第 10 个仪表盘进模型，反向计分）", ""]
    if r:
        day, last = r
        add += [f"![大盘恐惧贪婪](../reports/sbi/大盘恐惧贪婪.png)", "",
                f"- {day:%Y-%m-%d} 大盘恐贪 {last:.0f}：" + ("极度恐慌" if last < 20 else "恐慌" if last < 40 else "中性" if last <= 60 else "贪婪" if last <= 80 else "极度贪婪")
                + "。巴菲特：别人恐惧我贪婪，所以在模型里越恐惧越看多。", ""]
    else:
        add += ["暂无数据。", ""]
    add += ["## 个股恐惧贪婪信号（SQRC-FG）", ""] + fg_signals()
    add += ["## 个股仪表盘（Stock Dashboard · 关注股）", "",
            "六格：恐惧贪婪 + 股价、场外 / 暗池卖空量、短期趋势、看涨期权成交、Put/Call、隐含波动率（后五格和 365 日均值比）。💭 观察。", ""]
    add += stock_dashboards()
    if MD.is_file():
        txt = MD.read_text(encoding="utf-8")
        cut = txt.find("\n## 大盘恐惧贪婪（MegaFG 式")
        if cut >= 0:
            txt = txt[:cut]
        MD.write_text(txt.rstrip() + "\n" + "\n".join(add) + "\n", encoding="utf-8")
    print("幸运模型：大盘恐惧贪婪图 + 个股仪表盘已更新")
    return 0


if __name__ == "__main__":
    sys.exit(main())
