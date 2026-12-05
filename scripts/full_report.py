"""完整分析报告（模型自动出）：技术（详细）+ 主力资金（详细）+ 情绪 + 大盘 + 基本面/事件 + 情景与交易计划。

用法：python scripts/full_report.py NVDA [TSLA ...]
输出：reports/full/<代码>.md、shared/分析报告/<代码>.md；结论写入统一信号 data/signals/分析报告.csv（观察，零票，纸面打分）。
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

RES = Path(os.environ.get("RESULT_DIR_STOCK", ROOT / "backtests" / "results"))
ARROW = {1: "🐂 偏多", 0: "➖ 中性", -1: "🐻 偏空"}


def f(x, n=2):
    return "—" if x is None or not np.isfinite(x) else f"{x:,.{n}f}"


def pct(x, n=1):
    return "—" if x is None or not np.isfinite(x) else f"{x:+.{n}%}"


def quiet(fn, *a):
    buf = io.StringIO()
    try:
        with redirect_stdout(buf):
            fn(*a)
    except Exception as e:  # noqa: BLE001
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


def patterns(d, atr):
    """基于摆动点的形态识别（描述用，未回测）。"""
    c = float(d["Close"].iloc[-1])
    hi, lo = swing_levels(d, window=3, lookback=90)
    hi, lo = hi.dropna(), lo.dropna()
    found = []
    # 结构：高低点
    if len(hi) >= 2 and len(lo) >= 2:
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
        for j in range(n - 1, 1, -1):
            for i in range(j - 2, -1, -1):
                p1, p2 = (Lw[i], Lw[j]) if kind == "双底" else (H[i], H[j])
                ext = Lw.min() if kind == "双底" else H.max()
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
    score = 0
    score += 1 if close > m50 and s50 > 0 else -1 if close < m50 and close < m200 and s50 < 0 else 0
    pats = patterns(d, atr)
    ptxt = " ".join(x[1] for x in pats)
    if "已突破颈线" in ptxt or "已向上突破" in ptxt:
        score += 1
    if "已跌破颈线" in ptxt or "已向下跌破" in ptxt:
        score -= 1
    score = int(np.clip(score, -1, 1))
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
    L += [f"- **{k}**：{txt}" for k, txt in pats] or ["- 没有识别出清晰形态。"]
    ct = candle_today(d)
    if ct:
        L.append(f"- **K 线**：{ct}")
    facts = {"close": close, "atr": atr, "m50": m50, "m200": m200, "vr": vr, "pats": pats}
    return L, score, facts


# ---------------- 资金 ----------------

def money_block(t, close):
    txt_mf = (RES / f"mainforce_{t}.txt").read_text(encoding="utf-8") if (RES / f"mainforce_{t}.txt").is_file() else ""
    txt_lv = (RES / f"levels_{t}.txt").read_text(encoding="utf-8") if (RES / f"levels_{t}.txt").is_file() else ""
    daily = RES / f"mainforce_{t}_daily.csv"
    L, score = [], 0
    if daily.is_file():
        D = pd.read_csv(daily, index_col=0)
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
        b5, b15 = big.tail(5).sum(), big.sum()
        dist = p15 > 0.03 and b15 < 0
        accu = p15 < -0.03 and b15 > 0
        score = (1 if b5 > 0 and b15 > 0 else -1 if b5 < 0 and b15 < 0 else 0)
        score = -1 if dist else 1 if accu else score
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
    return L, score


# ---------------- 情绪 / 大盘 / 基本面 ----------------

def sentiment_block(t, d, spy):
    from quant_lab import fear_greed as fg
    L, score = [], 0
    try:
        comp = fg.components(d, benchmark=spy)
        s = fg.score(comp)
        now, ago = float(s.iloc[-1]), float(s.iloc[-6])
        L.append(f"- 恐惧贪婪 v3：**{now:.0f}（{fg.label(now)}）**，5 天前 {ago:.0f}；主要原因：{fg.drivers(comp.iloc[-1])}")
        low5 = float(s.tail(10).min())
        if low5 <= 25 and now > low5 + 5:
            L.append(f"- ✅ **恐慌消退**：近 10 天最低 {low5:.0f}，现在回升到 {now:.0f}（回测有效的买入条件）")
            score = 1
        elif now >= 75:
            L.append("- 💭 贪婪区：追高风险大")
            score = -1
        elif now <= 25:
            L.append("- 💭 恐惧区，还没回升：等恐慌消退")
    except Exception as e:  # noqa: BLE001
        L.append(f"- 恐惧贪婪计算失败：{type(e).__name__}")
    six = sixa_item(t)
    sa = six.get("dimensions", {}).get("SA", {}).get("metrics", {}) if six else {}
    soc = sa.get("社交热度") or {}
    if soc:
        L.append(f"- 社交热度：排名 {soc.get('热度排名')}，提及 {soc.get('提及次数')}（前一天 {soc.get('24h前提及')}）；暗池 {soc.get('暗池方向')}")
    if sa.get("W3恐惧分") is not None:
        L.append(f"- W3 恐惧分：{sa['W3恐惧分']}")
    return L, score


def sixa_item(t):
    p = ROOT / "docs/sixa.json"
    if not p.is_file():
        return {}
    try:
        return json.loads(p.read_text(encoding="utf-8")).get("instruments", {}).get(t, {})
    except Exception:  # noqa: BLE001
        return {}


def market_block(spy):
    L, score = [], 0
    if spy is not None and len(spy) > 200:
        m200 = spy.rolling(200).mean().iloc[-1]
        above = spy.iloc[-1] > m200
        score = 1 if above else -1
        L.append(f"- SPY {spy.iloc[-1]:.2f}，200 日线 {m200:.2f}（{pct(spy.iloc[-1] / m200 - 1)}）→ {'在上方，可正常仓位' if above else '**跌破，总仓位降到 40–60%**'}")
    try:
        m = json.loads((ROOT / "docs/sixa.json").read_text(encoding="utf-8")).get("market", {})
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


def fund_block(t):
    six = sixa_item(t)
    L = []
    if six:
        fa = six.get("dimensions", {}).get("FA", {}).get("metrics", {})
        ea = six.get("dimensions", {}).get("EA", {}).get("metrics", {})
        if fa:
            L.append(f"- 价值分 {fa.get('价值分')}（前 20% 才算 ✅ 价值因子入选）；盈利能力 z {fa.get('盈利能力')}；应计质量 z {fa.get('应计质量')}；SUE {fa.get('SUE')}")
            fh = (fa.get("Finnhub 观察") or {}).get("recommendation") or {}
            if fh:
                L.append(f"- 分析师买入占比 {fh.get('buy_share', 0):.0%}，近 1 月变化 {fh.get('change_1m_pp', 0):+.1f} 个百分点")
        if ea:
            e = ea.get("Finnhub 下次财报") or {}
            if e:
                L.append(f"- 下次财报 {e.get('date')}（{e.get('days_to_earnings')} 天后，{e.get('session', '')}）")
            if ea.get("近90天内部人"):
                L.append(f"- 近 90 天内部人：{ea['近90天内部人']}")
            cal = ea.get("美国官方日程") or {}
            if cal:
                L.append("- 宏观日程：" + "，".join(f"{k} {v.get('date')}" for k, v in cal.items()))
        hw = six.get("historical_win_rate") or {}
        if hw:
            L.append(f"- 📐 历史同档：下月上涨比例 {hw.get('上涨概率', 0):.0%}（{hw.get('月数')} 个月样本）")
    return L or ["- （6A 没有覆盖这只股票的基本面 / 事件数据）"]


# ---------------- 计划 ----------------

def plan_block(close, atr, res, sup, total, pats):
    R = [x for x in res if x["价位"] > close * 1.003]
    S = [x for x in sup if x["价位"] < close * 0.997]
    kr = next((x for x in R if x["星"] >= 3), R[0] if R else None)          # 关键阻力
    ks = next((x for x in S if x["星"] >= 2), S[0] if S else None)          # 关键支撑
    kr2 = next((x for x in R if kr and x["价位"] > kr["价位"] + atr and x["星"] >= 2), None)
    ks2 = next((x for x in S if ks and x["价位"] < ks["价位"] - atr and x["星"] >= 2), None)
    up = int(np.clip(33 + 9 * total, 12, 60))
    dn = int(np.clip(33 - 9 * total, 12, 60))
    L = ["| 情景 | 可能性（💭 规则估算，未回测） | 路径 |", "|---|---|---|",
         f"| 🐂 向上 | {up}% | 放量收盘站上 {f(kr['价位']) if kr else '—'} → {f(kr2['价位']) if kr2 else '—'} |",
         f"| ➖ 震荡 | {100 - up - dn}% | {f(ks['价位']) if ks else '—'} – {f(kr['价位']) if kr else '—'} 之间 |",
         f"| 🐻 向下 | {dn}% | 收盘跌破 {f(ks['价位']) if ks else '—'} → {f(ks2['价位']) if ks2 else '—'} |", ""]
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


def main(tickers):
    from quant_lab import signals as sg
    spy_d = load("SPY", start=(pd.Timestamp.today() - pd.Timedelta(days=1400)).strftime("%Y-%m-%d"))
    spy = spy_d["Close"]
    out_dir = ROOT / "reports" / "full"
    sh = ROOT / "shared" / "分析报告"
    out_dir.mkdir(parents=True, exist_ok=True)
    sh.mkdir(parents=True, exist_ok=True)
    sig_rows, day = [], None
    for t in tickers:
        t = t.upper().replace(".", "-")
        import levels_report
        import main_force_report
        e1 = quiet(levels_report.main, t)
        e2 = quiet(main_force_report.main, t)
        d = load(t, start=(pd.Timestamp.today() - pd.Timedelta(days=1400)).strftime("%Y-%m-%d"))
        day = d.index[-1].date()
        tl, ts, fx = tech_block(t, d, spy)
        ml, ms = money_block(t, fx["close"])
        sl, ss = sentiment_block(t, d, spy)
        kl, ks = market_block(spy)
        lv_txt = (RES / f"levels_{t}.txt").read_text(encoding="utf-8") if (RES / f"levels_{t}.txt").is_file() else ""
        res, sup = parse_levels(lv_txt)
        total = ts + ms + ss + ks
        stance = "偏多" if total >= 2 else "偏空" if total <= -2 else "中性"
        close, atr = fx["close"], fx["atr"]
        head = [f"# {t} 完整分析报告 · {day} 收盘 {close:.2f}", "",
                f"> **模型结论：{stance}**（技术 {ts:+d}、资金 {ms:+d}、情绪 {ss:+d}、大盘 {ks:+d}，合计 {total:+d}）。"
                "打分是 💭 规则，未回测；✅ 只有价值因子、恐慌消退、波动预测经过验证。不构成投资建议。", "",
                "## 一、结论速览", "", "| 维度 | 判断 |", "|---|---|",
                f"| 技术 | {ARROW[ts]} |", f"| 主力资金 | {ARROW[ms]} |", f"| 情绪 | {ARROW[ss]}（逆向：恐慌消退 = 多，贪婪 = 空） |",
                f"| 大盘 | {ARROW[ks]} |", ""]
        lv_lines = ["", "### 2.5 关键价位（★ 越多越重要）", "", "| 阻力 | 距离 | 依据 |", "|---|---|---|"]
        lv_lines += [f"| {x['价位']:.2f} {'★' * x['星']} | {x['距离%']:+.1f}% | {x['依据'][:40]} |" for x in res[:6]]
        lv_lines += ["", "| 支撑 | 距离 | 依据 |", "|---|---|---|"]
        lv_lines += [f"| {x['价位']:.2f} {'★' * x['星']} | {x['距离%']:+.1f}% | {x['依据'][:40]} |" for x in sup[:6]]
        body = (head + ["## 二、技术分析（详细）", ""] + tl + lv_lines + ["", "## 三、主力资金（详细）", ""] + ml
                + ["## 四、情绪", ""] + sl + ["", "## 五、大盘环境", ""] + kl + ["", "## 六、基本面与事件", ""] + fund_block(t)
                + ["", "## 七、情景与交易计划", ""] + plan_block(close, atr, res, sup, total, fx["pats"])
                + ["", "---", "数据：Alpaca SIP（日线、逐笔）、雅虎延迟期权、FINRA、SEC、Finnhub、FRED、Cboe。"
                   + (f" 注意：{e1 or ''} {e2 or ''}" if (e1 or e2) else ""), "不构成投资建议。"])
        text = "\n".join(body) + "\n"
        (out_dir / f"{t}.md").write_text(text, encoding="utf-8")
        (sh / f"{t}.md").write_text(text, encoding="utf-8")
        print(text)
        if stance != "中性":
            stop = (res[0]["价位"] if res else close + 2 * atr) if stance == "偏空" else (sup[1]["价位"] if len(sup) > 1 else close - 2 * atr)
            sig_rows.append({"代码": t, "方向": "多" if stance == "偏多" else "空", "强度": 50 + 5 * abs(total),
                             "止损": round(float(stop), 2), "状态": "观察"})
        if os.getenv("FULL_PUSH") == "1" and os.getenv("DISCORD_WEBHOOK_URL"):
            import requests
            short = "\n".join(head[:3] + ["", "**计划**"] + plan_block(close, atr, res, sup, total, fx["pats"])[:9])
            requests.post(os.environ["DISCORD_WEBHOOK_URL"], json={"content": short[:1990], "username": "量化信号"}, timeout=30)
    if sig_rows and day:
        f_ = ROOT / "data" / "signals" / "分析报告.csv"
        keep = []
        if f_.is_file():  # 同一天分多次跑时，保留当天其他股票的结论
            old = pd.read_csv(f_, dtype={"日期": str})
            same = old[(old["日期"] == str(day)) & ~old["代码"].isin([r["代码"] for r in sig_rows])]
            keep = same.drop(columns=["日期"]).to_dict("records")
        sg.write("分析报告", keep + sig_rows, day)


if __name__ == "__main__":
    main(sys.argv[1:] or ["NVDA"])
