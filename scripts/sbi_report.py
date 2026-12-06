"""幸运模型：每日生成 10 个仪表盘 + 总评的 7 档评级、仪表图、每档历史回测。

输出：
  shared/幸运模型.md        今日读数 + 每档之后 SPY 20 / 60 日表现（10 年回测，不重叠样本）
  reports/sbi/仪表盘.png       W3Data 风格的 10 个半圆仪表 + 总评
  data/sbi/history.csv         每日各仪表盘档位分数（−3…+3）和总评
💭 观察工具，属于 SQRC 管理中心（SMC），不进 SQM、不改票数。不构成投资建议。
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
from quant_lab import sbi  # noqa: E402

MD = ROOT / "shared" / "幸运模型.md"
PNG = ROOT / "reports" / "sbi" / "仪表盘.png"
HIST = ROOT / "data" / "sbi" / "history.csv"
COLORS = ["#8b0000", "#d9434e", "#f4a3a8", "#7a1f8a", "#a8d8a0", "#4caf50", "#1b6e20"]
DESC = {
    "McClellan累积": "广度趋势（个股涨跌家数累积）",
    "DIX暗池": "暗池买入比例（5 日均）",
    "OBV能量潮": "SPY 量能潮偏离",
    "CMF资金流": "SPY 蔡金资金流 20 日",
    "资管仓位": "CFTC 资管标普期货净多占比",
    "10年美债": "10 年美债 20 日下降为多",
    "美元指数": "美元 20 日走弱为多",
    "VIX期限结构": "VIX3M ÷ VIX，越平静越多",
    "净流动性": "美联储净流动性 4 周变化",
    "大盘恐惧贪婪": "大盘恐惧贪婪（反向：越恐惧越看多）",
}


def gauge(ax, score, title, sub):
    from matplotlib.patches import Wedge

    for i, col in enumerate(COLORS):
        ax.add_patch(Wedge((0, 0), 1.0, 180 - (i + 1) * 180 / 7, 180 - i * 180 / 7, width=0.35, color=col))
    if pd.notna(score):
        ang = np.deg2rad(180 - (score + 3.5) * 180 / 7)
        ax.annotate("", xy=(0.8 * np.cos(ang), 0.8 * np.sin(ang)), xytext=(0, 0),
                    arrowprops=dict(arrowstyle="-|>", color="#1f3bd6", lw=2))
    ax.plot(0, 0, "o", color="#1f3bd6", ms=5)
    ax.set_xlim(-1.1, 1.1)
    ax.set_ylim(-0.25, 1.15)
    ax.set_aspect("equal")
    ax.axis("off")
    ax.set_title(title, fontsize=11, fontweight="bold")
    ax.text(0, -0.2, f"{sbi.label(score)}  {sub}", ha="center", fontsize=9, color="#333")


def draw(sc: pd.DataFrame, cols: list[str]) -> None:
    from full_report import _plt

    plt = _plt()
    last = sc.iloc[-1]
    fig, axes = plt.subplots(4, 3, figsize=(10, 12))
    axes = axes.ravel()
    gauge(axes[0], last["总评"], "幸运模型总评", f"{last['总评分']:+.2f}（{int(last['有效数'])} 个）")
    for ax in axes[1:3]:
        ax.axis("off")
    for ax, k in zip(axes[3:], cols):
        gauge(ax, last[k], k, "")
    fig.suptitle(f"幸运模型 · {sc.index[-1]:%Y-%m-%d} · 观察，不构成投资建议", fontsize=13)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    PNG.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(PNG, dpi=90)
    plt.close(fig)


def render(g: pd.DataFrame, sc: pd.DataFrame, bt: pd.DataFrame) -> str:
    last = sc.iloc[-1]
    day = sc.index[-1].date()
    tot = last["总评"]
    L = [f"# 幸运模型 · {day}", "",
         "幸运模型：专门学习 W3Data 的方法（见 `shared/W3Data学习笔记.md`），再用我们自己的数据训练。10 个大盘指标都按“过去 3 年历史分位”翻成同一套 7 档，"
         "再平均成总评。💭 属于 SQRC，和 SQM 独立分开，不进 SQM、不改票数。不构成投资建议。", "",
         f"## 今日总评：**{sbi.label(tot)}**（{last['总评分']:+.2f}，{int(last['有效数'])} 个仪表盘有效）", ""]
    b = bt[(bt["仪表盘"] == "总评") & (bt["档位"] == sbi.label(tot))]
    for _, r in b.iterrows():
        L.append(f"- 历史上总评为「{r['档位']}」之后 SPY {r['周期']}：平均 {r['平均收益']:+.1%}（全部平均 {r['全部平均']:+.1%}），"
                 f"胜率 {r['胜率']:.0%}，期间平均最大回撤 {r['平均最大回撤']:.1%}，样本 {r['样本']}")
    L += ["", "## 10 个仪表盘", "", "| 仪表盘 | 看什么 | 今日 | 档位 | 这一档之后 SPY 20 日（样本） |", "|---|---|---:|---|---|"]
    for k in [c for c in g.columns]:
        v = g[k].dropna()
        val = f"{v.iloc[-1]:.3g}" if len(v) else "—"
        lv = sbi.label(last[k])
        r = bt[(bt["仪表盘"] == k) & (bt["档位"] == lv) & (bt["周期"] == "20日")]
        hist = f"{r['平均收益'].iloc[0]:+.1%}，胜率 {r['胜率'].iloc[0]:.0%}（{int(r['样本'].iloc[0])}）" if len(r) else "—"
        L.append(f"| {k} | {DESC.get(k, '')} | {val} | {lv} | {hist} |")
    L += ["", "## 每一档之后的表现（SPY，t+1 开盘买入，不重叠样本）", "",
          "读法：比较“平均收益”和“全部平均”。样本少于 20 的结论不可靠。", ""]
    for H in ("20日", "60日"):
        L += [f"### {H}", "", "| 仪表盘 | 档位 | 样本 | 平均收益 | 胜率 | 平均最大回撤 |", "|---|---|---:|---:|---:|---:|"]
        for _, r in bt[bt["周期"] == H].iterrows():
            L.append(f"| {r['仪表盘']} | {r['档位']} | {r['样本']} | {r['平均收益']:+.1%} | {r['胜率']:.0%} | {r['平均最大回撤']:.1%} |")
        L.append("")
    L += ["## 说明", "",
          "- **初步发现（2026-12-05）**：广度、OBV、CMF 和总评在 20 日周期上更像**反向信号**——“看空”档之后 SPY 平均涨得更多，但期间回撤也更深；“看多”档之后反而偏弱。"
          "和 W3Data 的读法相反，样本不大，**待用数据中心 10 年、更多指数复核**（排给 Codex）。",
          "- 宏观类（10 年美债、美元、VIX 期限结构、净流动性、DIX）历史只有 1–3 年，回测样本太少，只看当前档位。",
          "- McClellan 累积用 data/kline 现有个股（非时点成分）；资管仓位按 CFTC 公布日可用。",
          "- 和 W3Data 的差别：它的 Lipper 基金流向我们用 CFTC 资管仓位代替；10Y−2Y 利差暂缺，用 VIX 期限结构代替。", ""]
    return "\n".join(L)


def publish(sc: pd.DataFrame) -> None:
    """总评写进 data/signals（成绩单单独打分，观察 0 票）。不进 SQM、不写今日清单——SQM 独立。"""
    last = sc.iloc[-1]
    day = sc.index[-1]
    tot = last["总评"]
    if pd.notna(tot):
        from quant_lab import signals as sg

        direction = "多" if tot >= 1 else ("空" if tot <= -1 else "中性")
        sg.write("幸运模型", [{"代码": "SPY", "方向": direction, "强度": int(abs(tot) * 20), "止损": "", "状态": "观察"}], day)



def main() -> int:
    g = sbi.gauges()
    sc = sbi.score_table(g)
    s = sbi.spy()
    bt = pd.concat([sbi.backtest_levels(sc[k], s).assign(仪表盘=k) for k in list(g.columns) + ["总评"]], ignore_index=True)
    HIST.parent.mkdir(parents=True, exist_ok=True)
    sc.dropna(how="all", subset=list(g.columns)).round(3).to_csv(HIST, date_format="%Y-%m-%d")
    MD.write_text(render(g, sc, bt), encoding="utf-8")
    draw(sc, list(g.columns))
    publish(sc)
    print(f"幸运模型：{sc.index[-1].date()} 总评 {sbi.label(sc['总评'].iloc[-1])}（{sc['总评分'].iloc[-1]:+.2f}）")
    return 0


if __name__ == "__main__":
    sys.exit(main())
