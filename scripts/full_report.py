"""完整分析报告（模型自动出）：技术（详细）+ 主力资金（详细）+ 情绪 + 大盘 + 基本面/事件 + 情景与交易计划。

用法：python scripts/full_report.py NVDA [TSLA ...]
输出：reports/full/<代码>.md、shared/分析报告/<代码>.md；历史优势明确时写入观察信号。
环境变量 FULL_PUSH=1 且有 DISCORD_WEBHOOK_URL 时，把摘要推到 Discord。

标注：✅ 回测验证有效 · 📐 计算 / 历史统计 · 💭 观察或规则判断（未回测）。不构成投资建议。
"""
from __future__ import annotations

import io
import json
import os
import re
import sys
from contextlib import redirect_stdout
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from tech_report import indicators, load, swing_levels  # noqa: E402
from quant_lab import full_report_calibration as calibration  # noqa: E402
from quant_lab import report_evidence as evidence, sip_sessions  # noqa: E402
from quant_lab import unified_model as um  # noqa: E402

RES = Path(os.environ.get("RESULT_DIR_STOCK", ROOT / "backtests" / "results"))
ARROW = {None: "— 数据不足", 1: "🐂 偏多", 0: "➖ 中性", -1: "🐻 偏空"}


def f(x, n=2):
    return "—" if x is None or not np.isfinite(x) else f"{x:,.{n}f}"


def pct(x, n=1):
    return "—" if x is None or not np.isfinite(x) else f"{x:+.{n}%}"


def quiet(fn, *a):
    buf = io.StringIO()
    try:
        with redirect_stdout(buf):
            fn(*a)
    except (Exception, SystemExit) as e:
        return f"出错：{type(e).__name__}"
    return None


def section(text: str, start: str, end: str | None) -> list[str]:
    lines = text.splitlines()
    try:
        i = next(k for k, ln in enumerate(lines) if ln.strip().startswith(start))
    except StopIteration:
        return []
    j = next((k for k in range(i + 1, len(lines)) if end and lines[k].strip().startswith(end)), len(lines))
    return [ln.rstrip() for ln in lines[i + 1:j] if ln.strip()]


LEVEL_RE = re.compile(r"^\s*([\d.]+)（.*?，([+-][\d.]+)%）(★+)\s+(.*)$")


def parse_levels(text: str):
    res, sup = [], []
    side = res  # “六、综合”标题行本身就是上方阻力位
    for ln in section(text, "六、综合", "七、"):
        if "上方阻力" in ln:
            side = res
            continue
        if "下方支撑" in ln:
            side = sup
            continue
        m = LEVEL_RE.match(ln)
        if m and side is not None:
            side.append({"价位": float(m[1]), "距离%": float(m[2]), "星": len(m[3]), "依据": m[4].strip()})
    return res, sup


# ---------------- 技术 ----------------

def weekly(d):
    w = d.resample("W-FRI").agg({"Open": "first", "High": "max", "Low": "min", "Close": "last", "Volume": "sum"}).dropna()
    c = w["Close"]
    out = {f"MA{n}": c.rolling(n).mean().iloc[-1] for n in (10, 30, 40)}
    dl = c.diff()
    rsi = 100 - 100 / (1 + dl.clip(lower=0).ewm(alpha=1 / 14).mean() / (-dl.clip(upper=0)).ewm(alpha=1 / 14).mean())
    out["RSI"] = float(rsi.iloc[-1]) if len(c) > 20 else np.nan
    out["本周"] = c.iloc[-1] / c.iloc[-2] - 1 if len(c) > 1 else np.nan
    out["近8周涨"] = int((dl.tail(8) > 0).sum())
    return out


def patterns(d, atr=None, *, scoring_only=False):
    """基于摆动点的形态识别（描述用，未回测）。"""
    c = float(d["Close"].iloc[-1])
    hi, lo = swing_levels(d, window=3, lookback=90)
    hi, lo = hi.dropna(), lo.dropna()
    found = []
    # 结构：高低点
    if not scoring_only and len(hi) >= 2 and len(lo) >= 2:
        hh, hl = hi.iloc[-1] > hi.iloc[-2], lo.iloc[-1] > lo.iloc[-2]
        found.append(("结构", "高点抬高、低点抬高 → 上升结构" if hh and hl else
                      "高点降低、低点降低 → 下降结构" if not hh and not hl else
                      "高点降低、低点抬高 → 收敛（三角整理）" if not hh and hl else "高点抬高、低点降低 → 扩散（波动加大）"))
    # 双底 / 双顶：近 40 根 K 线里，两个低点（高点）相差 ≤3%、都在区间极值 3% 内、中间反弹（回落）≥5%，
    # 且之前是下跌（上涨）趋势；两种都有时只保留更近的那一个
    cand = []
    x = d.tail(40)
    H, Lw, n = x["High"].to_numpy(), x["Low"].to_numpy(), len(x)
    for kind in ("双底", "双顶"):
        best = None
        ext = Lw.min() if kind == "双底" else H.max()
        for j in range(n - 1, 1, -1):
            for i in range(j - 2, -1, -1):
                p1, p2 = (Lw[i], Lw[j]) if kind == "双底" else (H[i], H[j])
                if abs(p2 - p1) / p1 > 0.03:
                    continue
                if kind == "双底" and (max(p1, p2) > ext * 1.03 or min(p1, p2) > ext * 1.01):
                    continue
                if kind == "双顶" and (min(p1, p2) < ext * 0.97 or max(p1, p2) < ext * 0.99):
                    continue
                neck = H[i:j + 1].max() if kind == "双底" else Lw[i:j + 1].min()
                depth = neck - min(p1, p2) if kind == "双底" else max(p1, p2) - neck
                k0 = len(d) - n + i  # 第一个点在全序列里的位置；之前 15 天要有一段下跌（上涨）走进来
                before = float(d["Close"].iloc[max(k0 - 15, 0)])
                if depth / neck < 0.05 or (kind == "双底" and before < p1 * 1.05) or (kind == "双顶" and before > p1 * 0.95):
                    continue
                best = (i, j, p1, p2, neck, depth)
                break
            if best:
                break
        if not best:
            continue
        i, j, p1, p2, neck, depth = best
        if kind == "双底":
            tgt = neck + depth
            st = "已突破颈线、正在回踩" if neck <= c <= neck * 1.03 else "已突破颈线" if c > neck else "筑底中，未突破"
        else:
            tgt = neck - depth
            st = "已跌破颈线、正在反抽" if neck * 0.97 <= c <= neck else "已跌破颈线" if c < neck else "做顶中，未跌破"
        cand.append((j, kind, f"{x.index[i].date()} {p1:.2f} / {x.index[j].date()} {p2:.2f}，颈线 {neck:.2f}，{st}，量度目标 ≈ {tgt:.2f}"))
    if cand:
        _, kind, txt = max(cand, key=lambda q: q[0])
        found.append((kind, txt))
    # 三角形
    if len(hi) >= 3 and len(lo) >= 2:
        h3, l2 = hi.iloc[-3:], lo.iloc[-2:]
        if h3.is_monotonic_decreasing and abs(l2.iloc[-1] - l2.iloc[-2]) / l2.iloc[-2] < 0.025:
            base = l2.mean()
            st = "已向下跌破" if c < base * 0.99 else "尚未跌破"
            found.append(("下降三角形", f"高点 {' → '.join(f'{x:.2f}' for x in h3)}，底边 ≈ {base:.2f}，{st}，量度目标 ≈ {base - (h3.iloc[0] - base):.2f}"))
    if len(lo) >= 3 and len(hi) >= 2:
        l3, h2 = lo.iloc[-3:], hi.iloc[-2:]
        if l3.is_monotonic_increasing and abs(h2.iloc[-1] - h2.iloc[-2]) / h2.iloc[-2] < 0.025:
            top = h2.mean()
            st = "已向上突破" if c > top * 1.01 else "尚未突破"
            found.append(("上升三角形", f"低点 {' → '.join(f'{x:.2f}' for x in l3)}，顶边 ≈ {top:.2f}，{st}，量度目标 ≈ {top + (top - l3.iloc[0]):.2f}"))
    if scoring_only:
        return found
    # 斐波那契：52 周高点到之后最低点（或低点到之后高点）
    y = d.tail(252)
    ih = y["High"].idxmax()
    after = y.loc[ih:]
    il = after["Low"].idxmin()
    H, Lw = y["High"].max(), after["Low"].min()
    if H > Lw and il > ih:
        reb = d.loc[il:, "High"].max()
        r = (reb - Lw) / (H - Lw)
        lv = {k: Lw + k * (H - Lw) for k in (0.236, 0.382, 0.5, 0.618)}
        found.append(("斐波那契", f"{ih.date()} 高 {H:.2f} → {il.date()} 低 {Lw:.2f}；之后最高反弹到 {reb:.2f}（收回 {r:.0%}）；"
                      + "，".join(f"{int(k * 1000) / 10}% {v:.2f}" for k, v in lv.items())))
    return found


def candle_today(d):
    try:
        import kline_patterns as kp
        p, cx = kp.patterns(d), kp.context(d)
    except Exception:  # noqa: BLE001
        return None
    names = [n for n in p.columns[p.iloc[-1].to_numpy()]]
    if not names:
        return "今天没有典型蜡烛图形态。"
    x = cx.iloc[-1]
    where = "在支撑附近" if x["近支撑"] else "在阻力附近" if x["近阻力"] else "不在关键位置"
    return f"今天出现：{'、'.join(names)}；{where}，{'放量' if x['放量'] else '缩量'}。（📐 我们的回测：单根形态对大盘股无效，只看位置+放量+次日确认）"


def pattern_score(pats):
    descriptions = " ".join(text for _, text in pats)
    return int(any(s in descriptions for s in ("已突破颈线", "已向上突破"))) - int(
        any(s in descriptions for s in ("已跌破颈线", "已向下跌破")))


def tech_block(t, d, spy):
    D = indicators(d)
    r, c = D.iloc[-1], D["Close"]
    close, atr = float(r["Close"]), float(r["ATR14"])
    m20, m50, m200 = r["SMA20"], r["SMA50"], r["SMA200"]
    s50 = D["SMA50"].iloc[-1] / D["SMA50"].iloc[-11] - 1
    s200 = D["SMA200"].iloc[-1] / D["SMA200"].iloc[-21] - 1
    order = "多头排列（20>50>200）" if m20 > m50 > m200 else "空头排列（20<50<200）" if m20 < m50 < m200 else "交错"
    y = d.tail(252)
    hi52, lo52 = y["High"].max(), y["Low"].min()
    w = weekly(d)
    v = d["Volume"]
    up = c.diff() > 0
    last10 = D.tail(10)
    upv = last10["Volume"][last10["Close"].diff() > 0].mean()
    dnv = last10["Volume"][last10["Close"].diff() <= 0].mean()
    obv21 = (D["OBV"].iloc[-1] - D["OBV"].iloc[-22]) / v.tail(21).sum()
    rs20 = c.iloc[-1] / c.iloc[-21] - spy.iloc[-1] / spy.iloc[-21] if spy is not None and len(spy) > 21 else np.nan
    hist_prev = D["MACD_hist"].iloc[-2]
    vr = float(v.iloc[-1] / v.tail(50).mean())
    # 打分（💭 规则，未回测）
    pats = patterns(d, atr)
    score = int(np.clip(calibration.trend_score(c).iloc[-1] + pattern_score(pats), -1, 1))
    L = [f"### 2.1 趋势", "",
         f"- 日线均线：20 日 {f(m20)}（{pct(close / m20 - 1)}）、50 日 {f(m50)}（{pct(close / m50 - 1)}）、200 日 {f(m200)}（{pct(close / m200 - 1)}）→ **{order}**",
         f"- 均线方向：50 日线近 10 天 {pct(s50)}，200 日线近 20 天 {pct(s200)}",
         f"- 周线：10 周 {f(w['MA10'])}、30 周 {f(w['MA30'])}、40 周 {f(w['MA40'])}；周 RSI {f(w['RSI'], 0)}；本周 {pct(w['本周'])}，近 8 周 {w['近8周涨']} 涨",
         f"- 位置：52 周高 {f(hi52)}（距 {pct(close / hi52 - 1)}）、低 {f(lo52)}（距 {pct(close / lo52 - 1)}）；20 日相对 SPY {pct(rs20)}",
         "", "### 2.2 动能与波动", "",
         f"- RSI(14) {f(r['RSI14'], 0)}（5 天前 {f(D['RSI14'].iloc[-6], 0)}）；MACD 柱 {f(r['MACD_hist'])}（前一日 {f(hist_prev)}，{'放大' if abs(r['MACD_hist']) > abs(hist_prev) else '缩小'}）",
         f"- ATR {f(atr)}（日均波动 {atr / close:.1%}）；布林 %B {f(r['BB_pctB'])}，带宽 {r['BB_width']:.1%}（一年中位数 {D['BB_width'].tail(252).median():.1%}）",
         "", "### 2.3 量价", "",
         f"- 今日量 = 50 日均量的 **{vr:.2f} 倍**；近 5 日 / 60 日均量 {v.tail(5).mean() / v.tail(60).mean():.2f}",
         f"- 近 10 天：上涨日平均量 {f(upv / 1e6, 1)}M，下跌日平均量 {f(dnv / 1e6, 1)}M → "
         + ("**放量上涨、缩量下跌（健康）**" if upv > dnv * 1.1 else "**缩量上涨、放量下跌（偏弱）**" if dnv > upv * 1.1 else "量能均衡"),
         f"- 20 日上涨日成交占比 {(v.where(up, 0).tail(20).sum() / v.tail(20).sum()):.0%}；OBV 近 21 天 {pct(obv21, 0)}（占同期成交量）",
         "", "### 2.4 形态（📐 识别 · 💭 未回测）", ""]
    if "ADX14" in D:
        L += [f"- ADX(14) {f(r['ADX14'], 1)}，+DI {f(r['PDI14'], 1)}，−DI {f(r['MDI14'], 1)}", ""]
    L += [f"- **{k}**：{txt}" for k, txt in pats] or ["- 没有识别出清晰形态。"]
    ct = candle_today(d)
    if ct:
        L.append(f"- **K 线**：{ct}")
    facts = {"close": close, "atr": atr, "m50": m50, "m200": m200, "vr": vr, "pats": pats}
    return L, score, facts


# ---------------- 资金 ----------------

def money_block(t, close, sessions=None, *, archive=False):
    txt_mf = (RES / f"mainforce_{t}.txt").read_text(encoding="utf-8") if (RES / f"mainforce_{t}.txt").is_file() else ""
    txt_lv = (RES / f"levels_{t}.txt").read_text(encoding="utf-8") if (RES / f"levels_{t}.txt").is_file() else ""
    daily = ROOT / "data/flow" / f"{t}.csv" if archive else RES / f"mainforce_{t}_daily.csv"
    if archive:
        txt_mf = ""
        if not daily.is_file() and "-" in t:
            daily = ROOT / "data/flow" / f"{t.replace('-', '.')}.csv"
    L, score, mf = [], None, {}
    if daily.is_file() and (sessions is None or len(sessions)):
        D_full = pd.read_csv(daily, index_col=0, parse_dates=True).sort_index()
        if sessions is not None and len(sessions):
            D_full = D_full.loc[D_full.index <= pd.Timestamp(sessions[-1])]
            D = D_full.reindex(sessions[-15:])
        else:
            D = D_full
        if D.empty:
            return ["资金逐笔档案没有有效记录。"], None, {}
        big = D["大单净买"] / 1e6
        act = D["主动净流入"] / 1e6
        streak, sgn = 0, np.sign(big.iloc[-1])
        for x in big[::-1]:
            if np.sign(x) == sgn and sgn != 0:
                streak += 1
            else:
                break
        chg = D["收盘"].diff()
        upbig = big[chg > 0].sum()
        p15 = D["收盘"].iloc[-1] / D["收盘"].iloc[0] - 1
        b5, b15 = big.tail(5).sum(min_count=5), big.sum(min_count=15)
        dist = p15 > 0.03 and b15 < 0
        accu = p15 < -0.03 and b15 > 0
        value = calibration.money_score(D["收盘"], D["大单净买"]).iloc[-1]
        score = int(value) if pd.notna(value) else None
        flow_archive = ROOT / "data/flow" / f"{t}.csv"
        if not flow_archive.is_file() and "-" in t:
            flow_archive = ROOT / "data/flow" / f"{t.replace('-', '.')}.csv"
        dual_src = D_full
        if not archive and flow_archive.is_file():
            arch_df = pd.read_csv(flow_archive, index_col=0, parse_dates=True).sort_index()
            if len(D):
                arch_df = arch_df.loc[arch_df.index <= D.index[-1]]
            if not arch_df.empty and "大单净买" in arch_df.columns:
                dual_src = arch_df
        dual = evidence.flow_dual_windows(dual_src, windows=(1, 5, 20, 60), sessions=sessions)
        mf = {"D": D.dropna(subset=["收盘", "大单净买"]), "b5": b5, "b15": b15, "streak": streak, "sgn": sgn,
              "dist": dist, "accu": accu, "p15": p15, "upbig": upbig, "dual": dual}
        ratios = evidence.flow_ratios(D)
        L += [f"- 大单净额 / 筛选后成交额，5 日 {pct(ratios[5])}，15 日 {pct(ratios[15])}。"]
        if sessions is not None and t in evidence.FUNDS:
            peer = evidence.FUNDS[t]
            ref = evidence.flow_ratios(evidence.flow_frame(ROOT, peer, sessions[-15:]))
            L += [f"- 同行业 ETF {peer}，相同交易日资金比例，5 日 {pct(ref[5])}，15 日 {pct(ref[15])}。"]
        def _fmt_m(v):
            if not pd.notna(v) or not np.isfinite(v):
                return "—"
            vm = v / 1e6
            return f"{vm/100:+.2f} 亿" if abs(vm) >= 100 else f"{vm:+.1f} M"
        L += ["", "### 3.0.1 大单净买双口径对照（全部 vs 去掉月度期权到期日，💭 观察）", "",
              "| 窗口 | 全部口径（净买 / 占成交） | 去掉到期日（净买 / 占成交） |",
              "|---|---:|---:|"]
        for w in (1, 5, 20, 60):
            a_w, e_w = dual["all"][w], dual["ex_opex"][w]
            L.append(f"| {w} 日 | {_fmt_m(a_w['big'])}（{pct(a_w['ratio'])}） | {_fmt_m(e_w['big'])}（{pct(e_w['ratio'])}） |")
        L.append("")
        if archive:
            cols = [c for c in ("收盘", "成交额", "大单净买", "场外大宗") if c in D]
            L += ["", "| 交易日 | " + " | ".join(cols) + " |", "|---|" + "---:|" * len(cols)]
            L += ["| " + str(d.date()) + " | " + " | ".join(f(row[c]) for c in cols) + " |" for d,row in D.iterrows()]
            L.append("")
        if score is None:
            L += ["### 3.1 资金结论", "", f"- 最近 15 个交易日有 {len(mf['D'])} 个完整逐笔汇总，资金评分留空。", ""]
        else:
            L += ["### 3.1 资金结论（💭 未回测）", "",
                  f"- 近 15 天：价格 {pct(p15)}；大单净买 **{b15:+,.0f}M**；主动净流入 {act.sum():+,.0f}M；近 5 天大单 **{b5:+,.0f}M**",
                  f"- 最新一天大单 {big.iloc[-1]:+,.0f}M，已连续 **{streak} 天{'净买入' if sgn > 0 else '净卖出'}**",
                  f"- 上涨日的大单合计 {upbig:+,.0f}M → " + ("**涨的时候大户在卖（派发）**" if upbig < 0 else "上涨有大单跟进"),
                  "- 判断：" + ("**价涨资金出 → 派发**" if dist else "**价跌资金进 → 吸筹**" if accu else
                             "资金与价格同向" if np.sign(b15) == np.sign(p15) else "资金中性"), ""]
    if txt_mf:
        L += ["### 3.2 区间合计（Alpaca 全市场逐笔）", "", "```"] + section(txt_mf, "一、区间合计", "二、") + ["```", "",
              "### 3.3 逐日", "", "```"] + section(txt_mf, "二、逐日", "三、") + ["```", "",
              "### 3.4 大户在哪些价位买卖", "", "```"] + section(txt_mf, "四、结论", None)[:2] + ["```", ""]
    if txt_lv:
        L += ["### 3.5 近 60 天分价区资金（上涨日成交 − 下跌日成交）", "", "```"] + section(txt_lv, "七、", "八、") + ["```", "",
              "### 3.6 今日大单 / 暗池大宗", "", "```"] + section(txt_lv, "八、", None)[:10] + ["```", "",
              "### 3.7 期权仓位", "", "```"] + section(txt_lv, "四、期权", "五、") + ["```", ""]
    if not L:
        L = ["（没有资金数据：需要 Alpaca 钥匙）", ""]
    return L, score, mf


# ---------------- 情绪 / 大盘 / 基本面 ----------------

def sentiment_block(t, d, spy, snapshot):
    from quant_lab import fear_greed as fg

    comp = fg.components(d, benchmark=spy)
    curve = fg.score(comp)
    current = curve.iloc[-1]
    rule = calibration.stock_sentiment(curve).iloc[-1]
    signal = int(rule) if pd.notna(rule) else None
    low = curve.tail(10).min()
    if signal == 1:
        state = "恐慌消退"
    elif pd.isna(current):
        state = "数据不足"
    elif current <= 25:
        state = "恐慌"
    elif current >= 75:
        state = "贪婪"
    else:
        state = "中性"
    prior = curve.iloc[:-1].tail(252).dropna()
    percentile = prior.le(current).mean() if len(prior) >= 120 and pd.notna(current) else np.nan
    answer = f"{state}，v3 {f(current, 1)}"
    lines = [f"- 近 10 日最低 {f(low, 1)}，5 日变化 {f(current-curve.iloc[-6], 1)}，"
             f"20 日变化 {f(current-curve.iloc[-21], 1)}，过去一年历史分位 {evidence.label_number(percentile, True)}。",
             "- 恐慌 ≤25，近 10 日触及 25 以下或等于 25 后回升超过 5 分为恐慌消退，贪婪 ≥75。",
             f"- 主要驱动 {fg.drivers(comp.iloc[-1])}。", "",
             "| 个股分项 | 分数 |", "|---|---:|"]
    lines += [f"| {key} | {f(value*100, 1)} |" for key, value in comp.iloc[-1].items()]
    market = snapshot.get("market", {}).get("fear_greed_v3") or {}
    if evidence.day_value(market.get("as_of"), d.index[-1]) is not None:
        lines += ["", f"- 大盘 v3 {f(market.get('score'), 1)}。" + "，".join(f"{k} {f(v, 1)}" for k,v in market.get("components", {}).items())]
    sa = snapshot.get("instruments", {}).get(t, {}).get("dimensions", {}).get("SA", {}).get("metrics", {})
    social = sa.get("社交热度") or {}
    if evidence.day_value(social.get("数据日期"), d.index[-1]) is not None:
        lines.append(f"- 热度排名 {social.get('热度排名')}，提及 {social.get('提及次数')} 次。")
    aaii = evidence.dated_csv(ROOT / "data/aaii.csv", "week_ending", d.index[-1] - pd.Timedelta(days=2))
    if len(aaii):
        row = aaii.iloc[-1]
        lines.append(f"- AAII {row.week_ending.date()}，看多 {row.bullish}%，看空 {row.bearish}%。")
    return answer, lines, signal, curve


def chart_sentiment(ticker, curve, path):
    plt = _plt()
    last = curve.tail(252).dropna()
    if last.empty:
        return False
    fig, ax = plt.subplots(figsize=(9, 3))
    ax.axhspan(0, 25, alpha=.14, color="red")
    ax.axhspan(75, 100, alpha=.14, color="green")
    ax.plot(last.index, last)
    ax.set(ylim=(0, 100), title=f"{ticker} Fear & Greed v3", ylabel="0–100")
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)
    return True


def market_block(spy, snapshot):
    L, score = [], None
    if spy is not None and len(spy) > 200:
        m200 = spy.rolling(200).mean().iloc[-1]
        above = spy.iloc[-1] > m200
        score = int(calibration.market_score(spy).iloc[-1])
        L.append(f"- SPY {spy.iloc[-1]:.2f}，200 日线 {m200:.2f}（{pct(spy.iloc[-1] / m200 - 1)}）→ {'在上方，可正常仓位' if above else '**跌破，总仓位降到 40–60%**'}")
    try:
        m = snapshot.get("market", {})
        b, rz, vol = m.get("breadth") or {}, m.get("resonance") or {}, m.get("volatility") or {}
        if b:
            L.append(f"- 广度：站上 200 日线 {b.get('站上200日比例', 0):.0%}，McClellan {b.get('振荡器', 0):+.3f}，冲洗 {'是 🟡' if b.get('冲洗') else '否'}")
        if rz:
            L.append(f"- 共振：看多 {rz.get('看多')}、风险 {rz.get('风险')}")
        if vol:
            L.append(f"- VIX {vol.get('vix')}，VIX/VIX3M {vol.get('vix_ratio', 0):.2f}")
        fgv = m.get("fear_greed_v3") or {}
        if fgv.get("score") is not None:
            L.append(f"- 大盘恐惧贪婪 v3：{fgv['score']:.0f}")
    except Exception:  # noqa: BLE001
        pass
    return L, score


# ---------------- 计划 ----------------

def masters_block(t, day, extra=None):
    """六位大师框架（shared/核心系统-大师方法.md）：读当天共振榜（data/resonance_board.csv）+ 大盘状态 + 净流动性。
    返回 (一句话结论, 总览表行, 技术细节行, 资金细节行)。全部 💭 观察。"""
    import resonance_board as rb
    p = ROOT / "data/resonance_board.csv"
    if not p.is_file():
        return None, [], [], []
    r = pd.read_csv(p).set_index("代码")
    if t not in r.index:
        return None, ["> 这只股票不在共振榜名单里（data/kline），六位大师判断留空。", ""], [], []
    x = r.loc[t]
    g = lambda k, d="—": d if k not in x or pd.isna(x[k]) or x[k] == "" else x[k]  # noqa: E731
    spy_m = rb.market_status(rb.load(rb.K / "SPY.csv"))
    gate = {"确认上升": "正常仓位", "上升承压": "新仓减半", "调整中": "不开新仓"}[spy_m["状态"]]
    liq = "数据未到"
    lp = ROOT / "data/macro/net_liquidity.csv"
    if lp.is_file():
        lq = pd.read_csv(lp, index_col=0)
        if len(lq) > 13:
            a, b = lq["4周变化"].iloc[-1], lq["13周变化"].iloc[-1]
            liq = "上升" if a > 0 and b > 0 else "下降" if a < 0 and b < 0 else "震荡"
    ck = lambda b: "✓" if bool(b) is True else "✗"  # noqa: E731
    n4 = int(g("四师", 0))
    tech, mon, emo = int(g("技术", 0)), g("资金", None), g("情绪档", "")
    mon_ok = mon is not None and float(mon) > 0.005
    emo_ok = emo in ("恐慌消退", "中性")
    bottom, top = g("底部结论", ""), g("顶部结论", "")
    verdict = rb.decide(x) + ("（大盘" + spy_m["状态"] + " → " + gate + "）" if not rb.decide(x).startswith("⏳") else "")
    stop = g("底部止损", None)
    sup = g("支撑", None)
    stop_txt = f"{float(stop):.2f}" if stop is not None else (f"{float(sup) * 0.99:.2f}（支撑下方）" if sup is not None else "—")
    ex = extra or {}
    mc = rb.market_context()
    br = f"标普站上 200 日 {mc['上200']:.0%}，McClellan {mc['振荡器']:+.3f}" + ("，🟡 广度冲洗" if mc.get("冲洗") else "") if mc.get("上200") is not None else "广度数据未到"
    fgm = f"大盘恐惧贪婪 {mc['恐贪']:.0f}（{mc['恐贪档']}）" if mc.get("恐贪") is not None else "大盘恐惧贪婪未到"
    tdir = "偏多" if tech >= 4 else "偏空" if tech <= -4 else "中性"
    mdir = "流入" if mon_ok else "流出" if mon is not None and float(mon) < -0.005 else "中性"
    sdir = "恐慌消退（好时机）" if emo == "恐慌消退" else "贪婪（不追）" if emo == "贪婪" else emo or "—"
    same = tech >= 4 and mon_ok and emo != "贪婪"
    overview = [
        "| 方向 | 问题 | 用谁的方法 | 回答 | 判断 |", "|---|---|---|---|---|",
        f"| **大盘** | 能不能做、做多少？ | 欧奈尔 + 德鲁肯米勒 + 市场广度 | SPY {spy_m['状态']}，派发日 {spy_m['派发日']}，"
        f"{'跟进日 ' + pd.Timestamp(spy_m['跟进日']).strftime('%m-%d') if spy_m['跟进日'] is not None else '没有跟进日'}；净流动性 {liq}；{br} | {gate} |",
        f"| **① 技术** | 趋势怎样，到了什么位置？ | 米勒维尼 + 欧奈尔 RS + 8 指标 | 温斯坦 {g('阶段')}，{'符合' if '趋势模板' in str(g('书本', '')) else '不符合'}趋势模板，"
        f"RS {int(float(g('RS评级', 0)))}，8 指标 {tech:+d}，支撑 {f(g('支撑', None))} / 阻力 {f(g('阻力', None))} | {tdir} |",
        f"| **② 资金** | 大户在买还是在卖？ | 主力大单 + 威科夫 | 5 日大单 {'—' if mon is None else f'{float(mon):+.1%}'}，{g('威科夫', '无明显区间')}，"
        f"量价比 {float(g('量价比', float('nan'))):.2f}，派发日 {int(float(g('派发日', 0))) if g('派发日', None) is not None else '—'} | {mdir} |",
        f"| **③ 情绪** | 时机到没有？ | 恐惧贪婪（巴菲特：别人恐惧我贪婪）+ 泰珀 | 个股 {ex.get('情绪', g('情绪档'))}；{fgm}；{'泰珀买点' if g('泰珀', False) else '不是泰珀买点'} | {sdir} |",
        f"| 基本面 | 便不便宜、好不好？ | 巴菲特 | {'价值前 20%' if g('师_巴菲特', False) else '不在价值前 20% 或 β≥1'}（β {float(g('β', float('nan'))):.2f}）；{ex.get('基本面', '')} | "
        f"{'便宜稳健' if g('师_巴菲特', False) else '—'} |",
        f"| 期权 | 支撑阻力、恐慌还是贪婪？ | Put/Call 墙 + P/C 比 | {ex.get('期权', '—')} | — |",
        "", f"**三项同向？** 技术 {tdir}｜资金 {mdir}｜情绪 {emo or '—'} → {'✅ 同向' if same else '❌ 不同向，等'}。"
        f"　**四大师** {n4}/4（威科夫 {ck(g('师_威科夫', False))} 欧奈尔 {ck(g('师_欧奈尔', False))} 巴菲特 {ck(g('师_巴菲特', False))} 米勒维尼 {ck(g('师_米勒维尼', False))}）", "",
    ]
    detail_t = [
        "### 2.0 大师技术判断（💭 观察）", "",
        f"- **趋势（米勒维尼 / 温斯坦）**：{g('阶段')}；{'✓ 符合' if '趋势模板' in str(g('书本', '')) else '✗ 不符合'}趋势模板；ADX {float(g('ADX值', float('nan'))):.0f}（≥20 有趋势）。",
        f"- **相对强度（欧奈尔）**：RS 评级 {int(float(g('RS评级', 0)))}；20 日 / 60 日跑赢 SPY {float(g('相对20', float('nan'))):+.1%} / {float(g('相对60', float('nan'))):+.1%}；离 52 周高 {float(g('离52周高', 0)):+.0%}。",
        f"- **8 指标共振**：{tech:+d}/8，偏多指标：{g('多头指标')}。",
        f"- **股性（欧内斯特·陈）**：{g('股性')}（Hurst {float(g('Hurst', float('nan'))):.2f}，半衰期 {float(g('半衰期', float('nan'))):.0f} 天）→ "
        + ("低买高卖，别追突破。" if g("股性") == "回归型" else "突破追随。" if g("股性") == "趋势型" else "两种方法都要确认。"),
        f"- **书本信号**：{g('书本')}。",
        f"- **底部判断**：{bottom or '不在底部区'}" + (f"（{int(g('底部分', 0))}/8；已满足：{g('底部满足')}；还缺：{g('底部缺')}）" if bottom else "") + "。",
        f"- **顶部 / 派发判断**：{top or '不在顶部区'}" + (f"（{int(g('顶部分', 0))}/8；派发日 {int(g('派发日', 0))}；已满足：{g('顶部满足')}；还缺：{g('顶部缺')}）" if top else "") + "。",
        f"- **支撑 / 阻力（机构成本、成交密集区）**：{f(g('支撑', None))} / {f(g('阻力', None))}。", "",
    ]
    detail_m = [
        "### 3.0 大师资金判断（💭 观察）", "",
        f"- **主力大单（5 日净买 ÷ 成交额）**：{'—' if mon is None else f'{float(mon):+.2%}'} → "
        + ("流入，确认上涨。" if mon_ok else "流出，没有确认。" if mon is not None and float(mon) < -0.005 else "中性。"),
        f"- **威科夫筹码**：{g('威科夫', '没有明显吸筹 / 派发区间')}；量价比 {float(g('量价比', float('nan'))):.2f}（>1.2 吸筹、<0.8 派发）。",
        f"- **欧奈尔派发日（个股，25 日）**：{int(g('派发日', 0)) if g('派发日', None) is not None else '—'}（≥4 要小心）。",
        f"- **空头回补天数**：{f(g('回补天数', None), 1)}。", "",
    ]
    tsc = g("趋势分", None)
    tsc_txt = f"｜趋势总分 {float(tsc):.0f}（{rb.trend_word(float(tsc))}）" if tsc is not None else ""
    return f"{verdict}{tsc_txt}｜止损 {stop_txt}", overview, detail_t, detail_m



def quiet_masters(t, day, extra=None):
    try:
        return masters_block(t, day, extra)
    except Exception as exc:  # noqa: BLE001  报告其他部分照常出
        print(f"{t} 六位大师判断失败：{type(exc).__name__} {exc}")
        return None, [], [], []


def plan_block(close, atr, res, sup):
    R = [x for x in res if x["价位"] > close * 1.003]
    S = [x for x in sup if x["价位"] < close * 0.997]
    kr = next((x for x in R if x["星"] >= 3), R[0] if R else None)          # 关键阻力
    ks = next((x for x in S if x["星"] >= 2), S[0] if S else None)          # 关键支撑
    kr2 = next((x for x in R if kr and x["价位"] > kr["价位"] + atr and x["星"] >= 2), None)
    ks2 = next((x for x in S if ks and x["价位"] < ks["价位"] - atr and x["星"] >= 2), None)
    L = ["| 情景 | 价格路径 |", "|---|---|",
         f"| 🐂 向上 | 放量收盘站上 {f(kr['价位']) if kr else '—'} → {f(kr2['价位']) if kr2 else '—'} |",
         f"| ➖ 震荡 | {f(ks['价位']) if ks else '—'} – {f(kr['价位']) if kr else '—'} 之间 |",
         f"| 🐻 向下 | 收盘跌破 {f(ks['价位']) if ks else '—'} → {f(ks2['价位']) if ks2 else '—'} |", ""]
    rows = []
    if ks and kr:
        entry = ks["价位"]
        stop = entry - 1.0 * atr
        near = next((x for x in S if stop < x["价位"] < entry), None)
        if near:
            stop = near["价位"] - 0.3 * atr
        rr = (kr["价位"] - entry) / (entry - stop)
        rows.append(("A 回踩买", f"{f(entry)} 附近止跌（{ks['依据'][:16]}）", f(stop),
                     f(kr["价位"]) + (f" → {f(kr2['价位'])}" if kr2 else ""), f"{rr:.1f} 倍", (entry - stop) / entry))
    if kr:
        entry = kr["价位"] * 1.005
        stop = kr["价位"] - 1.2 * atr
        t2 = kr2["价位"] if kr2 else entry + 2.5 * atr
        rows.append(("B 突破买", f"放量收盘站上 {f(kr['价位'])}", f(stop), f(t2), f"{(t2 - entry) / (entry - stop):.1f} 倍", (entry - stop) / entry))
    if rows:
        L += ["| 方案 | 入场 | 止损 | 目标 | 盈亏比 | 每 10 万资金仓位（单笔风险 1%） |", "|---|---|---|---|---|---|"]
        L += [f"| {a} | {b} | {c} | {d_} | {e} | 约 {min(0.01 / risk, 0.10) * 1e5:,.0f} 美元 |" for a, b, c, d_, e, risk in rows]
        L.append("")
        L.append("盈亏比低于 1.5 倍的方案不建议做。")
    if ks2 or ks:
        z = ks2 or ks
        L += ["", f"❌ **失效位**：收盘跌破 {f(z['价位'])}（{z['依据'][:24]}）"]
    return L



def _plt():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams["font.sans-serif"] = ["WenQuanYi Micro Hei", "WenQuanYi Zen Hei", "Noto Sans CJK SC", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False
    return plt


def chart_tech(t, d, res, sup, pats, path, n=90, marks=None):
    """技术图：K 线 + 20/50/150/200 日线（米勒维尼趋势模板）+ 威科夫交易区间 + 关键价位 + 形态颈线/目标
    + 结论 / 买点 / 止损线；下方成交量（涨蓝跌红）+ 50 日均量 + 欧奈尔派发日（▼）。"""
    marks = marks or {}
    plt = _plt()
    D = indicators(d)
    x = D.tail(n)
    idx = np.arange(len(x))
    up = x["Close"] >= x["Open"]
    fig, (a, b) = plt.subplots(2, 1, figsize=(10, 7.5), sharex=True, gridspec_kw={"height_ratios": [3, 1]})
    col = np.where(up, "#257de0", "#ec4647")
    a.vlines(idx, x["Low"], x["High"], color=col, lw=1)
    a.bar(idx, (x["Close"] - x["Open"]).abs().clip(lower=x["Close"] * 0.0008), bottom=x[["Open", "Close"]].min(axis=1), color=col, width=0.7)
    D["SMA150"] = D["Close"].rolling(150).mean()
    x = D.tail(n)
    for k, c_, ls in (("SMA20", "#f47230", "--"), ("SMA50", "#00b894", ":"), ("SMA150", "#0ea5e9", (0, (5, 2))), ("SMA200", "#6a4ce2", "-.")):
        if k in x:
            a.plot(idx, x[k], color=c_, ls=ls, lw=1.5, label=k.replace("SMA", "") + " 日线")
    # 威科夫交易区间：近 60 日高低（不含今天），淡色方框
    w60 = D.iloc[-61:-1]
    if len(w60) >= 40 and w60["High"].max() / w60["Low"].min() - 1 <= 0.30:
        a.axhspan(w60["Low"].min(), w60["High"].max(), xmin=max(0, (len(x) - 61) / len(x)), xmax=1, color="#a3a3a3", alpha=0.10)
        a.text(max(0, len(x) - 61), w60["High"].max(), " 威科夫区间（60 日）", fontsize=8, color="#525252", va="bottom")
    for lab, key, col_, ls_ in (("买点", "买点", "#1d4ed8", "-"), ("止损", "止损", "#dc2626", "-")):
        v = marks.get(key)
        if v is not None and np.isfinite(v):
            a.axhline(v, color=col_, lw=1.8, ls=ls_, alpha=0.9)
            a.text(0, v, f" {lab} {v:.2f}", color=col_, va="bottom", fontsize=9, fontweight="bold")
    gap = float(x["Close"].iloc[-1]) * 0.012  # 价位太近时只标星多的那个，避免文字重叠
    for name, lst, col_, va in (("阻力", res, "#b91c1c", "bottom"), ("支撑", sup, "#15803d", "top")):
        shown = []
        for lv in sorted(lst[:5], key=lambda q: -q["星"]):
            if any(abs(lv["价位"] - s_) < gap for s_ in shown) or len(shown) >= 3:
                continue
            shown.append(lv["价位"])
            a.axhline(lv["价位"], color=col_, lw=0.8, alpha=0.7)
            a.text(len(x) - 1, lv["价位"], f" {name} {lv['价位']:.2f} {'★' * lv['星']}", color=col_, va=va, ha="right", fontsize=8)
    txt = " ".join(p for _, p in pats)
    for lab, rx, c_ in (("颈线", r"颈线 ([\d.]+)", "#6a4ce2"), ("底边", r"底边 ≈ ([\d.]+)", "#6a4ce2"),
                        ("顶边", r"顶边 ≈ ([\d.]+)", "#6a4ce2"), ("目标", r"量度目标 ≈ ([\d.]+)", "#0f766e")):
        m = re.search(rx, txt)
        if m:
            v = float(m[1])
            a.axhline(v, color=c_, lw=1.4, ls="--")
            a.text(0, v, f"{lab} {v:.2f}", color=c_, va="bottom", fontsize=9, fontweight="bold")
    a.set_title(f"{t} 技术图（近 {n} 日）" + (f"｜{re.sub(r'[^\w\s（）/+，、｜.:-]', '', marks['结论']).strip()}" if marks.get("结论") else "") + "\nK 线、均线（20/50/150/200）、威科夫区间、关键价位、买点 / 止损", loc="left", fontsize=11)
    a.legend(loc="upper left", fontsize=8, ncol=3)
    a.grid(alpha=0.25)
    b.bar(idx, x["Volume"] / 1e6, color=col, width=0.7)
    b.plot(idx, D["Volume"].rolling(50).mean().tail(n).to_numpy() / 1e6, color="#888780", ls="--", lw=1.2, label="50 日均量")
    dist = ((D["Close"].pct_change() <= -0.002) & (D["Volume"] > D["Volume"].shift())).tail(n).to_numpy()
    di = idx[dist]
    if len(di):
        b.scatter(di, (x["Volume"].to_numpy()[dist] / 1e6) * 1.05, marker="v", color="#7f1d1d", s=18, label="派发日（欧奈尔）", zorder=3)
    b.set_title("成交量（百万股；蓝 = 上涨日，红 = 下跌日；▼ = 派发日）", loc="left", fontsize=10)
    b.legend(loc="upper left", fontsize=8)
    b.grid(alpha=0.25, axis="y")
    ticks = idx[:: max(len(idx) // 8, 1)]
    b.set_xticks(ticks)
    b.set_xticklabels([str(x.index[i].date())[5:] for i in ticks])
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def chart_money(t, mf, path, d=None):
    """资金图：① 收盘价 ② 每天大单净买（蓝买红卖）③ 大单累计净买 ④ 近 60 日大单累计（data/flow）
    ⑤ 威科夫量价比（20 日上涨日量 ÷ 下跌日量，>1.2 吸筹、<0.8 派发）。"""
    D = mf.get("D")
    if D is None or not len(D):
        return False
    plt = _plt()
    xs = [str(i)[5:10] for i in D.index]
    big = D["大单净买"] / 1e6
    fp = ROOT / "data" / "flow" / f"{t}.csv"
    F = pd.read_csv(fp, index_col=0, parse_dates=True).tail(60) if fp.is_file() else None
    extra = F is not None and len(F) >= 20
    rows = 5 if (extra and d is not None) else 4 if (extra or d is not None) else 3
    fig, axes = plt.subplots(rows, 1, figsize=(10, 2.3 * rows + 1), gridspec_kw={"height_ratios": [1.2, 1.3, 1] + [1.1] * (rows - 3)})
    a, b, c = axes[:3]
    a.plot(xs, D["收盘"], marker="o", color="#257de0", lw=2)
    a.set_title("① 收盘价（近 15 日）", loc="left", fontsize=11)
    a.grid(alpha=0.25)
    b.bar(xs, big, color=np.where(big >= 0, "#257de0", "#ec4647"))
    for i, v in enumerate(big):
        b.annotate(f"{v:+.0f}", (xs[i], v), textcoords="offset points", xytext=(0, 6 if v >= 0 else -12), ha="center", fontsize=8)
    b.axhline(0, color="#333", lw=0.8)
    b.set_title("② 每天大单（≥20 万美元）净买入，百万美元：蓝 = 买，红 = 卖", loc="left", fontsize=11)
    b.grid(alpha=0.25, axis="y")
    c.plot(xs, big.cumsum(), color="#6a4ce2", lw=2, marker="s", ms=4)
    c.fill_between(xs, big.cumsum(), 0, color="#6a4ce2", alpha=0.1)
    c.axhline(0, color="#333", lw=0.8)
    c.set_title(f"③ 大单累计净买（{len(xs)} 天合计 {big.sum():+,.0f}M）", loc="left", fontsize=11)
    c.grid(alpha=0.25)
    plt.setp(c.get_xticklabels(), rotation=45, fontsize=8)
    k = 3
    if extra:
        from quant_lab.opex_calendar import is_monthly_opex, load_trading_calendar

        e = axes[k]
        k += 1
        cum = (F["大单净买"] / 1e6).cumsum()
        cal = d.index if d is not None and len(d) else load_trading_calendar(ROOT)
        opex_mask = is_monthly_opex(F.index, sessions=cal)
        cum_ex = (F["大单净买"].where(~opex_mask.to_numpy(), 0.0) / 1e6).cumsum()
        ex_ = [str(i)[5:10] for i in F.index]
        e.plot(ex_, cum, color="#0f766e", lw=2, label="全部大单累计（左轴，M）")
        e.plot(ex_, cum_ex, color="#ea580c", lw=1.8, ls="--", label="去掉到期日累计（左轴，M）")
        e.fill_between(ex_, cum, 0, color="#0f766e", alpha=0.08)
        e.axhline(0, color="#333", lw=0.8)
        e2 = e.twinx()
        e2.plot(ex_, F["收盘"], color="#9ca3af", lw=1.2, label="收盘（右轴）")
        e.set_title(
            f"④ 近 {len(F)} 日大单累计 vs 股价（全部 {cum.iloc[-1]:+,.0f}M / 去到期日 {cum_ex.iloc[-1]:+,.0f}M）",
            loc="left", fontsize=11,
        )
        e.legend(loc="upper left", fontsize=8)
        e.set_xticks(ex_[:: max(len(ex_) // 8, 1)])
        e.grid(alpha=0.25)
    if d is not None and len(d) > 40:
        g_ = axes[k]
        ch = d["Close"].diff()
        upv = d["Volume"].where(ch > 0, 0).rolling(20).sum()
        dnv = d["Volume"].where(ch < 0, 0).rolling(20).sum()
        ud = (upv / dnv.replace(0, np.nan)).tail(60)
        ux = [str(i)[5:10] for i in ud.index]
        g_.plot(ux, ud, color="#7c3aed", lw=2)
        g_.axhline(1.2, color="#15803d", ls="--", lw=1)
        g_.axhline(0.8, color="#b91c1c", ls="--", lw=1)
        g_.axhline(1.0, color="#333", lw=0.6)
        g_.set_title(f"⑤ 威科夫量价比（20 日上涨日量 ÷ 下跌日量）：现在 {ud.iloc[-1]:.2f}；>1.2 吸筹、<0.8 派发", loc="left", fontsize=11)
        g_.set_xticks(ux[:: max(len(ux) // 8, 1)])
        g_.grid(alpha=0.25)
    fig.suptitle(f"{t} 主力资金图（Alpaca 全市场逐笔 + 威科夫量价）", fontsize=13, fontweight="bold")
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return True


def direction_text(direction, stats):
    if direction:
        relative = "跑赢" if direction > 0 else "跑输"
        return f"历史同档显著{relative}同池基准，{'相对偏多' if direction > 0 else '相对偏空'}"
    if not stats:
        return "历史上无明显优势，中性（样本不足或交易日尚未完成）"
    return "历史上无明显优势，中性"


def calibration_table(scores, stats):
    by_horizon = dict(stats)
    lines = [f"📐 样本外组合 `{calibration.combination(*scores)}`（技术 / 资金 / 情绪 / 大盘，NA 为缺失）", "",
             "| 持有交易日 | 上涨比例 | 同池平均超额 | Newey–West t | 样本 / 交易日 | 期末跌超 5% |",
             "|---|---:|---:|---:|---:|---:|"]
    for horizon in calibration.HORIZONS:
        row = by_horizon.get(horizon)
        if row is None:
            lines.append(f"| {horizon} | — | — | — | 样本不足 | — |")
        else:
            lines.append(f"| {horizon} | {row['up']:.1%} | {row['mean_excess']:+.2%} | "
                         f"{f(row.get('newey_west_t'))} | {row['samples']} / {row['dates']} | {row['loss_5']:.1%} |")
    return [*lines, ""]


def pillar_summary(stats):
    if not stats:
        return "历史上无明显优势（样本不足或尚未校准）"
    description = "；".join(f"{h} 日超额 {pct(row['mean_excess'], 2)} / t {f(row.get('newey_west_t'))} / n={row['samples']}"
                           for h, row in stats)
    return description if calibration.historical_direction(stats) else f"历史上无明显优势。{description}"


def save_report_signals(processed, rows):
    from quant_lab import signals as sg

    path = sg.DIR / "分析报告.csv"
    old = pd.read_csv(path, dtype={"日期": str}) if path.is_file() else pd.DataFrame(columns=sg.COLS)
    for day, symbols in processed.items():
        current = old[(old["日期"] == str(day)) & ~old["代码"].isin(symbols)]
        keep = current.drop(columns=["日期"]).to_dict("records")
        new = rows.get(day, [])
        if path.is_file() or new:
            sg.write("分析报告", keep + new, day)


def summary_block(t, close, conclusion, ts, ms, ss, fx, mf):
    pats = dict(fx["pats"])
    why = []
    pat = next((f"{k}：{v.split('，')[-2] if '，' in v else v}" for k, v in fx["pats"] if k in ("双底", "双顶", "下降三角形", "上升三角形")), None)
    trend = "价格在 50 日线和 200 日线下方" if close < fx["m50"] and close < fx["m200"] else \
        "价格在 50 日线和 200 日线上方" if close > fx["m50"] and close > fx["m200"] else "价格在 50 日线和 200 日线之间"
    why.append(f"技术（{ARROW[ts]}）：{trend}" + (f"；{pat}" if pat else "") + (f"；{pats['结构']}" if "结构" in pats else ""))
    if ms is not None and mf:
        why.append(f"资金（{ARROW[ms]}）：15 天大单 {mf['b15']:+,.0f}M、近 5 天 {mf['b5']:+,.0f}M，连续 {mf['streak']} 天"
                   f"{'净买' if mf['sgn'] > 0 else '净卖'}" + ("；**价涨资金出（派发）**" if mf["dist"] else "；**价跌资金进（吸筹）**" if mf["accu"] else ""))
    why.append(f"情绪（{ARROW[ss]}）：" + ("恐慌开始消退 ✅" if ss == 1 else "偏贪婪，追高风险大" if ss == -1 else "没有极端读数" if ss == 0 else "情绪数据不足"))
    L = [f"**一句话：{t} · {conclusion}。**", "", "**当前读数**", ""]
    L += [f"{i}. {w}" for i, w in enumerate(why, 1)]
    return L


def main(tickers, *, daily_session=None):
    spy_d = load("SPY", start="2016-01-04")

    spy = spy_d["Close"]
    if daily_session is not None:
        spy = spy.loc[:daily_session]
    completed = set()
    if spy_d.attrs.get("source") == "alpaca_sip" and not spy.empty:
        last = spy.index[-1]
        try:
            schedule = sip_sessions.session_schedule(last - pd.Timedelta(days=10), last)
            completed = set(sip_sessions.completed_sessions(schedule))
        except Exception:  # Keep the report available when the trading calendar is unavailable.
            pass
    out_dir = ROOT / "reports" / "full"
    sh = ROOT / "shared" / "分析报告"
    out_dir.mkdir(parents=True, exist_ok=True)
    sh.mkdir(parents=True, exist_ok=True)
    sig_rows, processed, notifications, failed = {}, {}, [], []
    for t in tickers:
        t = t.upper().replace(".", "-")
        import levels_report
        import main_force_report
        try:
            d = load(t, start="2016-01-04")
            if daily_session is not None:
                d = d.loc[:daily_session]
                if d.empty or d.index[-1] != daily_session or d.attrs.get("source") != "alpaca_sip":
                    print(f"{t} 缺少目标交易日 Alpaca SIP 日线。")
                    failed.append(t)
                    continue
            if len(d) < 22:
                failed.append(t)
                continue
        except Exception as exc:
            print(f"{t} 日线读取失败（{type(exc).__name__}）")
            failed.append(t)
            continue
        day = d.index[-1].date()
        e1 = quiet(levels_report.main, t, d) if daily_session is not None else quiet(levels_report.main, t)
        e2 = None if daily_session is not None else quiet(main_force_report.main, t)
        tl, ts, fx = tech_block(t, d, spy)
        ml, ms, mf = money_block(t, fx["close"], spy.loc[:d.index[-1]].index, archive=daily_session is not None)
        snapshot = evidence.cutoff_snapshot(ROOT, day)
        emotion, sl, ss, curve = sentiment_block(t, d, spy, snapshot)
        option_answer, ol, option_score = evidence.option_block(ROOT, t, d, day, snapshot)
        fundamental_answer, fl, fs = evidence.fundamental_block(ROOT, t, day, snapshot)
        stock_spy = spy.loc[:d.index[-1]]
        kl, ks = market_block(stock_spy if d.index[-1] in stock_spy.index else None, snapshot)
        lv_txt = (RES / f"levels_{t}.txt").read_text(encoding="utf-8") if (RES / f"levels_{t}.txt").is_file() else ""
        res, sup = parse_levels(lv_txt)
        score_tuple = (ts, ms, ss, ks)
        stats = []
        if d.attrs.get("source") == "alpaca_sip" and pd.Timestamp(day) in completed:
            stats = calibration.scenario_stats(ROOT / "data/full_report_calibration.json", score_tuple, day)
        direction = calibration.historical_direction(stats)
        conclusion = direction_text(direction, stats)
        close, atr = fx["close"], fx["atr"]
        price_state = "站上" if close >= fx["m50"] else "低于"
        dimensions = [
            ("技术面", "趋势怎样，价格到了什么位置？", f"收盘 {close:.2f}，{price_state} 50 日线 {fx['m50']:.2f}", ts),
            ("资金面", "流向持续吗，是否确认走势？",
             f"近 5 / 15 日净额 {f(mf.get('b5'), 0)} / {f(mf.get('b15'), 0)} 百万美元", ms),
            ("情绪面", "处于恐慌、恐慌消退、中性还是贪婪？", emotion, ss),
            ("期权面", "波动和下行保护的价格多高？", option_answer, option_score),
            ("基本面", "盈利、现金流、估值和预期在怎么变？", fundamental_answer, fs),
        ]
        standalone = {
            name: calibration.pillar_history(ROOT / "data/full_report_calibration.json", name, score, day)
            if d.attrs.get("source") == "alpaca_sip" and pd.Timestamp(day) in completed else []
            for name, _, _, score in dimensions
        }
        mv, mo, mt, mm = quiet_masters(t, day, {"情绪": emotion, "期权": option_answer, "基本面": fundamental_answer})
        head = [f"# {t} 完整分析报告 · {day} 收盘 {close:.2f}", "",
                "## 一、结论与六个方向（技术第一、资金第二、情绪第三；方法来自六位大师，💭 观察）", ""]
        if mv:
            head += [f"> **{mv}**", ""] + mo
        report_session = um.expected_completed_session()
        head += ["### SQM 正式模型结论", "", um.format_formal_sqm(ROOT, t, report_session), "",
                 um.format_shared_analysis(ROOT, t, report_session), "",
                 "### 历史校准（五维打分，📐）", "", f"> {conclusion}。", "",
                "| 维度 | 描述判断 | 历史校准 |", "|---|---|---|"]
        head += [f"| {name} | 💭 {ARROW[value] if value is not None else '中性（未判方向）'} | "
                 f"{pillar_summary(standalone[name])} |" for name, question, answer, value in dimensions]
        head += ["", *calibration_table(score_tuple, stats)]
        lv_lines = ["", "### 2.5 关键价位（★ 越多越重要）", "", "| 阻力 | 距离 | 依据 |", "|---|---|---|"]
        lv_lines += [f"| {x['价位']:.2f} {'★' * x['星']} | {x['距离%']:+.1f}% | {x['依据'][:40]} |" for x in res[:6]]
        lv_lines += ["", "| 支撑 | 距离 | 依据 |", "|---|---|---|"]
        lv_lines += [f"| {x['价位']:.2f} {'★' * x['星']} | {x['距离%']:+.1f}% | {x['依据'][:40]} |" for x in sup[:6]]
        img_t, img_m, img_s = (out_dir / f"{t}_{name}.png" for name in ("技术图", "资金图", "恐惧贪婪图"))
        marks = {}
        if mv:
            marks["结论"] = mv.split("｜")[0]
            mm_ = re.search(r"止损 ([\d.]+)", mv)
            if mm_:
                marks["止损"] = float(mm_[1])
        if res:
            marks["买点"] = float(res[0]["价位"])  # 最近阻力 = 放量突破买点
        ok_t = quiet(chart_tech, t, d, res, sup, fx["pats"], img_t, 90, marks) is None and img_t.is_file()
        ok_m = bool(mf and len(mf["D"])) and quiet(chart_money, t, mf, img_m, d) is None and img_m.is_file()
        ok_s = curve.notna().any() and quiet(chart_sentiment, t, curve, img_s) is None and img_s.is_file()
        # 六宫格（用户 2026-12-06：“报告必出这个给我”，W3Data 式，用我们自己的数据）
        img_w = out_dir / f"{t}_六宫格.png"
        try:
            import w3_panels  # noqa: PLC0415
            w3_sum = w3_panels.draw(t, d, curve, img_w)
            w3_lines = w3_panels.read_lines(w3_sum)
        except Exception as exc:  # noqa: BLE001
            w3_lines, img_w = [f"- 六宫格生成失败：{type(exc).__name__}"], None
        summ = summary_block(t, close, conclusion, ts, ms, ss, fx, mf)

        def render(prefix):
            content = list(head)
            blocks = [
                ("二", "技术面", mt + tl + lv_lines, img_t if ok_t else None),
                ("三", "资金面", mm + ml, img_m if ok_m else None),
                ("四", "情绪面", sl, img_s if ok_s else None),
                ("五", "期权面", ol, None),
                ("六", "基本面", fl, None),
            ]
            for (number, name, section_lines, chart), (_, _, answer, value) in zip(blocks, dimensions):
                content += [f"## {number}、{name}", "", answer, ""]
                if chart:
                    content += [f"![{name}]({prefix}{chart.name})", ""]
                content += section_lines + ["", f"**维度结论** {ARROW[value] if value is not None else '中性（未判方向）'}。{answer}。",
                                            f"📐 历史校准 {pillar_summary(standalone[name])}。", ""]
            content += ["## 六宫格（恐惧贪婪 · 场外卖空 · 短线主力 · 看涨成交 · Put/Call · IV）", ""]
            if img_w is not None and img_w.is_file():
                content += [f"![六宫格]({prefix}{img_w.name})", ""]
            content += w3_lines + ["", "💭 观察：六格都和 365 日均值比；期权口径为我们的近月合约汇总，数值和 W3Data 网站不同，看方向不看绝对值。", ""]
            content += ["## 七、情景与交易计划", ""] + plan_block(close, atr, res, sup)
            content += ["", "## 八、总结判断", ""] + summ
            content += ["", "## 九、大盘背景", ""] + kl
            content += ["", "---", "数据：Alpaca SIP、FINRA、SEC、Finnhub、FRED、Cboe；期权仓位估算按档案标记。"
                        + (f" 注意：{e1 or ''} {e2 or ''}" if (e1 or e2) else ""), "不构成投资建议。"]
            return "\n".join(content) + "\n"

        (out_dir / f"{t}.md").write_text(render(""), encoding="utf-8")
        text = render("../../reports/full/")
        (sh / f"{t}.md").write_text(text, encoding="utf-8")
        print(text)
        if pd.Timestamp(day) in completed and d.attrs.get("source") == "alpaca_sip":
            processed.setdefault(day, set()).add(t)
        if direction:
            resistance = next((x["价位"] for x in res if x["价位"] > close), close + 2 * atr)
            support = next((x["价位"] for x in sup if x["价位"] < close), close - 2 * atr)
            sig_rows.setdefault(day, []).append({"代码": t, "方向": "多" if direction > 0 else "空",
                                                 "强度": 50, "止损": round(resistance if direction < 0 else support, 2),
                                                 "状态": "观察"})
        if direction:
            notifications.append((t, "\n".join([f"📊 **{t} 完整分析 · {day}**", "", *summ, "不构成投资建议。"])))
        if direction and daily_session is None and os.getenv("FULL_PUSH") == "1" and os.getenv("DISCORD_WEBHOOK_URL"):
            import requests
            short = "\n".join([f"📊 **{t} 完整分析 · {day}**", ""] + summ)
            files = {f"f{i}": (p.name, open(p, "rb"), "image/png") for i, p in enumerate((img_t, img_m, img_w)) if p is not None and p.is_file()}
            try:
                requests.post(os.environ["DISCORD_WEBHOOK_URL"], data={"content": short[:1990], "username": "量化信号"},
                              files=files or None, timeout=60)
            finally:
                for v in files.values():
                    v[1].close()
    save_report_signals(processed, sig_rows)
    return notifications, failed


if __name__ == "__main__":
    main(sys.argv[1:] or ["NVDA"])
