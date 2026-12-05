"""6A 多空清单：每只股票按 FA 基本面 / TA 技术 / MA 资金 / SA 情绪 / PA 宏观政策 / EA 事件 列出偏多和偏空信号，
再给模型档位与历史概率、关键价位。用法：python scripts/sixa_report.py TSLA [NVDA ...]
输出 shared/多空清单/<代码>.md 和汇总 shared/多空清单/汇总.csv。

每条信号都标注"已验证"（通过我们 t≥3 或事件检验）或"观察"（没回测或没通过）。缺数据的部分会写明跳过。
只描述现状，不构成投资建议。
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
OUT = ROOT / "shared" / "多空清单"

# 已通过检验的信号（来自 shared/待检验.md）
VERIFIED = {"非流动性", "VIX倒挂结束", "VIX恐慌回落"}


def sig(lst, side, dim, text, verified=False, status=None):
    lst.append({"方向": side, "维度": dim, "信号": text, "状态": status or ("已验证" if verified else "观察")})


def verified_lean(S) -> str:
    """综合结论只由已验证信号决定；观察项数量再多也不构成方向（用户 2026-12-05）。"""
    bull = sum(x["方向"] == "多" for x in S if x["状态"] == "已验证")
    bear = sum(x["方向"] == "空" for x in S if x["状态"] == "已验证")
    if not bull and not bear:
        return "无验证信号"
    return "偏多" if bull > bear else "偏空" if bear > bull else "多空分歧"


def ta_block(tk, S, history=None):
    from tech_report import indicators, load

    if history is None:
        history = load(tk, start=(pd.Timestamp.today() - pd.Timedelta(days=900)).strftime("%Y-%m-%d"))
    d = indicators(history)
    r, c = d.iloc[-1], d["Close"]
    info = {"收盘": float(r["Close"]), "ATR%": float(r["ATR14"] / r["Close"]),
            **{name: float(r[name]) for name in ("SMA20", "SMA50", "SMA200", "RSI14", "MACD_hist")}}
    if r["Close"] > r["SMA50"] and r["Close"] > r["SMA200"]:
        sig(S, "多", "TA", f"站上 50 日线（{r['SMA50']:.2f}）和 200 日线（{r['SMA200']:.2f}），趋势向上")
    elif r["Close"] < r["SMA50"] and r["Close"] < r["SMA200"]:
        sig(S, "空", "TA", f"跌破 50 日线和 200 日线，趋势向下")
    h, hp = r["MACD_hist"], d["MACD_hist"].iloc[-2]
    if h > 0 and h > hp:
        sig(S, "多", "TA", "MACD 柱为正且放大")
    elif h < 0 and h < hp:
        sig(S, "空", "TA", "MACD 柱为负且放大")
    if r["BB_pctB"] > 0.95 or r["RSI14"] > 75:
        sig(S, "空", "TA", f"位置偏高：布林%B {r['BB_pctB']:.2f}、RSI {r['RSI14']:.0f}，短线过度伸展")
    elif r["BB_pctB"] < 0.05 or r["RSI14"] < 30:
        sig(S, "多", "TA", f"超卖：布林%B {r['BB_pctB']:.2f}、RSI {r['RSI14']:.0f}")
    w = c.resample("W-FRI").last()
    if len(w) > 40:
        ma30 = w.rolling(30).mean().iloc[-1]
        sig(S, "多" if w.iloc[-1] > ma30 else "空", "TA", f"周线{'在' if w.iloc[-1] > ma30 else '跌破'} 30 周线（{ma30:.2f}）{'上方' if w.iloc[-1] > ma30 else ''}")
    ret20 = c.iloc[-1] / c.iloc[-21] - 1
    vr = d["Volume"].iloc[-20:].mean() / d["Volume"].iloc[-60:].mean()
    if ret20 > 0.05 and vr < 0.85:
        sig(S, "空", "TA", f"缩量上涨：20 日涨 {ret20:+.1%}，量只有 60 日均量的 {vr:.0%}")
    elif ret20 > 0.05 and vr > 1.2:
        sig(S, "多", "TA", f"放量上涨：20 日涨 {ret20:+.1%}，量为 60 日均量的 {vr:.0%}")
    elif ret20 < -0.05 and vr > 1.2:
        sig(S, "空", "TA", f"放量下跌：20 日跌 {ret20:+.1%}")
    breakout_block(d, S)
    up = (d["Volume"].where(c.diff() > 0, 0).iloc[-20:].sum()) / d["Volume"].iloc[-20:].sum()
    info["上涨日成交占比"] = float(up)
    info.update(risk_block(d, S))
    info.update(extra_indicators(r))
    return info, d


def extra_indicators(r) -> dict:
    """新增技术指标只展示数值（观察，#64 预先登记、待检验），不产生多空信号、不计票。"""
    out = {}
    for key, col, nd in (("EMA9", "EMA9", 2), ("EMA21", "EMA21", 2), ("ADX14", "ADX14", 1), ("+DI", "PDI14", 1),
                         ("-DI", "MDI14", 1), ("随机K", "STOCH_K", 1), ("随机D", "STOCH_D", 1),
                         ("离52周高点", "FROM_52W_HIGH", 3), ("OBV20日斜率", "OBV_SLOPE20", 3)):
        v = r.get(col)
        if v is not None and pd.notna(v):
            out[key] = round(float(v), nd)
    if "ADX14" in out:
        strength = "趋势明显" if out["ADX14"] >= 25 else "无明显趋势" if out["ADX14"] < 20 else "趋势偏弱"
        side = "多头占优" if out.get("+DI", 0) > out.get("-DI", 0) else "空头占优"
        out["趋势强度（观察）"] = f"{strength}，{side}"
    return out


def risk_block(d, S):
    """技术面里经过检验、但只用于风控的部分（不预测涨跌，不计票）：
    #27 趋势过滤（200 日线）：回撤约减半、少赚 2–3%/年；#26 海龟 2N 止损与 20 日低点离场：回撤明显减小。"""
    r, c = d.iloc[-1], d["Close"]
    out = {}
    if pd.notna(r.get("SMA200")):
        above = r["Close"] > r["SMA200"]
        out["风控·200日线"] = "上方" if above else "下方"
        sig(S, "中", "TA", f"趋势过滤：收盘{'在' if above else '跌破'} 200 日线（{r['SMA200']:.2f}）"
            + ("，按 #27 规则可正常持仓" if above else "，按 #27 规则应降低仓位（降回撤，不预测涨跌）"), status="风控有效")
    atr = r.get("ATR14")
    if pd.notna(atr) and len(c) >= 21:
        stop, low20 = r["Close"] - 2 * atr, float(d["Low"].iloc[-21:-1].min()) if "Low" in d else float(c.iloc[-21:-1].min())
        out["风控·2倍ATR止损"], out["风控·20日低点"] = round(float(stop), 2), round(low20, 2)
        sig(S, "中", "TA", f"止损参考：2 倍 ATR {stop:.2f}（距现价 {stop / r['Close'] - 1:+.1%}）、前 20 日低点 {low20:.2f}（#26 海龟规则）",
            status="风控有效")
    return out


def breakout_block(d, S):
    """突破信号（最近 3 个交易日内出现过就列出）。大盘股的 VCP 我们测过没有优势，标为观察。"""
    c, h, l_, v = d["Close"], d["High"], d["Low"], d["Volume"]
    v50 = v.rolling(50).mean()
    hi252, lo252 = h.shift(1).rolling(252).max(), l_.shift(1).rolling(252).min()
    hi55, lo55 = h.shift(1).rolling(55).max(), l_.shift(1).rolling(55).min()
    recent = d.index[-3:]
    for t in recent:
        tag = f"（{t:%m-%d}）"
        if c[t] > hi252[t]:
            sig(S, "多", "TA", f"突破 52 周新高 {hi252[t]:.2f}{'，并且放量 ' + format(v[t]/v50[t], '.1f') + ' 倍' if v[t] > 1.5 * v50[t] else '，但成交量没放大'}{tag}")
        elif c[t] > hi55[t]:
            sig(S, "多", "TA", f"突破 55 日高点 {hi55[t]:.2f}{'（放量）' if v[t] > 1.5 * v50[t] else '（缩量，可靠性较低）'}{tag}")
        if c[t] < lo252[t]:
            sig(S, "空", "TA", f"跌破 52 周新低 {lo252[t]:.2f}{tag}")
        elif c[t] < lo55[t]:
            sig(S, "空", "TA", f"跌破 55 日低点 {lo55[t]:.2f}{tag}")
        i = d.index.get_loc(t)
        if i >= 11 and c.iloc[i] > c.iloc[i - 1]:
            w = d.iloc[i - 10:i]
            down_vol = w["Volume"][w["Close"].diff() < 0]
            if len(down_vol) and v.iloc[i] > down_vol.max():
                sig(S, "多", "TA", f"口袋支点：上涨日成交量超过前 10 天任何一个下跌日{tag}")
    # 收缩形态（VCP 雏形）：最近三段 15 日振幅逐段收窄、成交量萎缩、价格在 50 日线上方
    rng = [(h.iloc[-k * 15:-(k - 1) * 15 or None].max() / l_.iloc[-k * 15:-(k - 1) * 15 or None].min() - 1) for k in (3, 2, 1)]
    if rng[0] > rng[1] > rng[2] and rng[2] < 0.08 and v.iloc[-15:].mean() < v50.iloc[-1] and c.iloc[-1] > c.rolling(50).mean().iloc[-1]:
        sig(S, "多", "TA", f"波动收缩（VCP 雏形）：三段振幅 {rng[0]:.0%} → {rng[1]:.0%} → {rng[2]:.0%}，量能萎缩；等放量突破 {h.iloc[-15:].max():.2f} 才算确认（大盘股 VCP 回测无优势）")


def levels_block(tk, d, S):
    from quant_lab import levels as lv

    spot = float(d["Close"].iloc[-1])
    L = []
    for name, a in lv.vwap_anchors(d).items():
        L.append((lv.anchored_vwap(d, a), f"VWAP {name}", 1.0))
    for label, win in (("近60天", 60), ("近1年", 252)):
        prof = lv.volume_profile(d.iloc[-win:])
        L.append((float(prof.idxmax()), f"{label}成交最密集", 2.0))
    for k in (10, 50, 100):
        b = np.floor(spot / k) * k
        L += [(b, "整数关口", 0.5), (b + k, "整数关口", 0.5)]
    cl = lv.cluster_levels(L, spot)
    res = cl[cl["价位"] > spot].sort_values("价位").head(2)
    sup = cl[cl["价位"] < spot].sort_values("价位", ascending=False).head(2)
    out = {"阻力": [(float(r["价位"]), r["来源"]) for _, r in res.iterrows()],
           "支撑": [(float(r["价位"]), r["来源"]) for _, r in sup.iterrows()]}
    if len(res) and res["价位"].iloc[0] / spot - 1 < 0.02:
        sig(S, "空", "TA", f"离上方阻力 {res['价位'].iloc[0]:.2f} 不到 2%")
    if len(sup) and 1 - sup["价位"].iloc[0] / spot < 0.03:
        sig(S, "多", "TA", f"靠近下方支撑 {sup['价位'].iloc[0]:.2f}（3% 以内）")
    return out


def ma_block(tk, S, card, cutoff=None):
    import re

    day = pd.Timestamp(cutoff or pd.Timestamp.now(tz="America/New_York").date()).normalize()
    if day.tzinfo is not None:
        day = day.tz_convert("America/New_York").tz_localize(None).normalize()
    p = ROOT / "data" / "flow" / f"{tk}.csv"
    info = {"逐笔状态": "当日缺数据", "资金用途": "观察"}
    if p.is_file():
        daily = pd.read_csv(p, index_col=0, parse_dates=True).sort_index()
        daily = daily.loc[~daily.index.duplicated(keep="last")].loc[:day].tail(15)
        daily = daily.dropna(subset=["大单净买", "成交额"])
        daily = daily.loc[daily["成交额"] > 0]
        if not daily.empty:
            latest = daily.index[-1]
            info["逐笔汇总日期"] = str(latest.date())
            if latest == day:
                info["逐笔状态"] = "当日已更新"
                info["当日大单净买估算(百万美元)"] = float(daily.iloc[-1]["大单净买"] / 1e6)
            if len(daily) >= 5:
                info[f"近{len(daily)}个有数据交易日大单净买(百万美元)"] = float(daily["大单净买"].sum() / 1e6)
                if daily["场外大宗"].sum() > 0:
                    info["大宗均价"] = float(
                        (daily["大宗均价"] * daily["场外大宗"]).sum() / daily["场外大宗"].sum()
                    )
    blk = ROOT / "shared" / "大宗日报.md"
    if blk.is_file():
        report = blk.read_text(encoding="utf-8")
        if report.splitlines()[:1] == [f"# 大宗交易日报 {day.date()}"]:
            row = re.search(
                rf"^\| {re.escape(tk)} \| \d+ \| \d+ \| [\d.]+% \| [\d.]+% \| [\d.]+ \| [\d.]+ \| (\d+) / (\d+) \|$",
                report, re.M,
            )
            if row:
                info["大宗高于/低于当日VWAP(百万美元)"] = f"{row[1]} / {row[2]}"
    if card and card.get("moneyflow") is not None:
        info["评分卡资金代理"] = card["moneyflow"]
    flow_context(info, S)
    return info


def flow_context(info, S):
    """主力资金只描述、不给方向：#21 大单 / 主动净流入 IC 不显著，#10 吸筹派发、CMF 无效。"""
    net = next((v for k, v in info.items() if k.startswith("近") and "大单净买" in k), None)
    if net is None:
        return
    today = info.get("当日大单净买估算(百万美元)")
    text = f"近 15 个有数据交易日大单净{'买' if net >= 0 else '卖'} {abs(net):,.0f} 百万美元"
    if today is not None:
        text += f"，当日净{'买' if today >= 0 else '卖'} {abs(today):,.0f} 百万美元"
    if info.get("大宗均价"):
        text += f"；场外大宗均价 {info['大宗均价']:.2f}"
    sig(S, "中", "MA", text + "（#21 回测无预测力，只作描述）")


def w3data():
    p = ROOT / "data" / "w3data" / "latest.json"
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def sa_block(tk, S, card, cutoff=None, w3=None, news=None):
    info = {}
    w3 = w3data() if w3 is None else w3
    fgs = w3.get("恐惧分", {})
    if tk in fgs:
        info["W3恐惧分"] = fgs[tk]
    if cutoff is None and tk in w3.get("价值前20", {}).get("名单", []):
        sig(S, "多", "FA", "价值因子：盈利收益率在标普前 20%（已验证有效：两期同向、验证期 t 2.0–3.8，持有 6–12 个月）")
    if card:
        fg = card.get("fg")
        info["恐惧贪婪"] = fg
        if fg is not None and fg >= 75:
            sig(S, "空", "SA", f"恐惧贪婪 {fg}（过热，逆向偏空）")
        elif fg is not None and fg <= 25:
            # #60：个股恐惧对价值质量组合是负增量（验证期 3 个月 −1.73%/批，p 0.03）；
            # 极度恐惧常见于财务困境股（Campbell 等 2008），所以不作逆向看多。
            sig(S, "中", "SA", f"恐惧贪婪 {fg}（个股极度恐惧：回测不是买点，先查负债、现金流等困境迹象）")
        iv, rv = card.get("iv"), card.get("rv20")
        if iv and rv:
            info["IV/RV"] = f"{iv}/{rv}"
            if iv < rv * 0.7:
                sig(S, "多", "SA", f"期权隐含波动 {iv}% 远低于实际波动 {rv}%（期权市场不恐慌）")
            elif iv > rv * 1.3:
                sig(S, "空", "SA", f"期权隐含波动 {iv}% 明显高于实际 {rv}%（有人在买保护）")
        if card.get("dp_dir") in ("偏多", "偏空"):
            # #9：FINRA 场外卖空占比 / DIX 回测无预测力（IC t 0.6），只描述，不给方向
            sig(S, "中", "SA", f"FINRA 场外卖空代理{card['dp_dir']}（#9 回测无预测力，只作描述）")
    hp = ROOT / "reports" / "popular"
    files = sorted(p for p in hp.glob("20*.csv") if cutoff is None or p.stem <= str(cutoff))
    if files:
        h = pd.read_csv(files[-1])
        col = next((c for c in h.columns if c.lower() in ("ticker", "代码", "symbol")), None)
        if col:
            row = h[h[col] == tk]
            if len(row):
                info["社交热度"] = row.to_dict("records")[0]
    try:
        from quant_lab import news_features as nf

        P = nf.panels(nf.load(), pd.DatetimeIndex([pd.Timestamp.today().normalize()]), [tk]) if news is None else news
        if P:
            s5 = P["新闻情绪5"].iloc[-1].get(tk)
            if pd.notna(s5):
                info["新闻情绪5日"] = float(s5)
                if s5 > 0.3:
                    sig(S, "多", "SA", f"近 5 天新闻情绪偏正面（{s5:+.2f}）")
                elif s5 < -0.3:
                    sig(S, "空", "SA", f"近 5 天新闻情绪偏负面（{s5:+.2f}）")
    except Exception:  # noqa: BLE001
        pass
    op = ROOT / "data" / "options_feat" / f"{tk}.csv"
    if op.exists():
        options = pd.read_csv(op).sort_values("date")
        if cutoff is not None:
            options = options.loc[options["date"].le(str(cutoff))]
    else:
        options = []
    if len(options):
        o = options.iloc[-1]
        info["期权读数日期"] = o["date"]
        if pd.notna(o.get("IV价差")):
            info["IV价差"] = float(o["IV价差"])
            if o["IV价差"] > 0.02:
                sig(S, "多", "SA", f"看涨期权比看跌贵（IV 价差 {o['IV价差']:+.3f}）")
            elif o["IV价差"] < -0.02:
                sig(S, "空", "SA", f"看跌期权比看涨贵（IV 价差 {o['IV价差']:+.3f}）")
        if pd.notna(o.get("偏斜")) and o["偏斜"] > 0.08:
            sig(S, "空", "SA", f"价外看跌期权特别贵（偏斜 {o['偏斜']:.3f}）")
    return info


def fa_block(tk, S, card, cutoff=None, archive=None):
    info = {}
    p = ROOT / "backtests" / "results" / "fundamental_z.csv.gz"
    if archive is not None or p.exists():
        z = archive if archive is not None else pd.read_csv(p, index_col=[0, 1], parse_dates=[0])
        try:
            stock = z.xs(tk, level=1).sort_index().dropna(how="all")
            if cutoff is not None:
                stock = stock.loc[:pd.Timestamp(cutoff)]
            last = stock.iloc[-1]
            info["财务因子日期"] = stock.index[-1].date()
            names = {"盈利收益率": "便宜（盈利收益率高）", "盈利能力": "盈利能力强", "应计质量": "利润现金含量高", "资产增长": "扩张克制", "SUE": "最近财报超预期"}
            neg = {"盈利收益率": "贵（盈利收益率低）", "盈利能力": "盈利能力弱", "应计质量": "利润现金含量低", "资产增长": "扩张过快", "SUE": "最近财报低于预期"}
            for k, v in last.items():
                if pd.isna(v):
                    continue
                info[k] = round(float(v), 2)
                if v > 0.7:
                    sig(S, "多", "FA", f"{names.get(k, k)}（行业内 z {v:+.1f}）")
                elif v < -0.7:
                    sig(S, "空", "FA", f"{neg.get(k, k)}（行业内 z {v:+.1f}）")
        except (KeyError, IndexError):
            info["说明"] = "没有该股票的财报因子"
    if card and card.get("value") is not None:
        info["价值分"] = card["value"]
    return info


def pa_block(S):
    info = {}
    try:  # VIX、VIX3M 用 FRED（雅虎偶尔取不到）；SPY 用 Alpaca
        from quant_lab import alpaca_data as ad
        from quant_lab.data import load_fred

        st = (pd.Timestamp.today() - pd.Timedelta(days=400)).strftime("%Y-%m-%d")
        vix, v3 = load_fred("VIXCLS", st).dropna(), load_fred("VXVCLS", st).dropna()
        r = (vix / v3).dropna()
        info.update({"VIX": round(float(vix.iloc[-1]), 2), "VIX/VIX3M": round(float(r.iloc[-1]), 3), "数据日": str(r.index[-1].date()),
                     "VIX/VIX3M近10日最高": f"{r.iloc[-10:].max():.3f}（{r.iloc[-10:].idxmax():%m-%d}）"})
        if r.iloc[-1] > 1:
            sig(S, "空", "PA", f"VIX 期限倒挂（{r.iloc[-1]:.2f}），市场处于急跌恐慌中")
        if (r.iloc[-1] < 0.95) and (r.iloc[-10:].max() > 1.05):
            sig(S, "多", "PA", f"VIX 倒挂刚结束：{r.iloc[-10:].idxmax():%m-%d} 比值 {r.iloc[-10:].max():.2f}，现在 {r.iloc[-1]:.2f}（恐慌退潮；事件统计上 120 日后多为上涨，但据此加仓在复测里没有稳定改善，只作观察）")
        spy = ad.daily("SPY", st)["Close"] if ad.has_keys() else None
        if spy is not None and len(spy) > 200:
            ma200 = spy.rolling(200).mean().iloc[-1]
            sig(S, "多" if spy.iloc[-1] > ma200 else "空", "PA", f"大盘 SPY {'在' if spy.iloc[-1] > ma200 else '跌破'} 200 日线（{ma200:.2f}）{'上方' if spy.iloc[-1] > ma200 else ''}")
    except Exception as e:  # noqa: BLE001
        info["说明"] = f"宏观数据取不到：{e}"
    try:  # 已验证：德鲁肯米勒式 流动性 × 趋势 → 总仓位
        from quant_lab import allocation as al

        st_ = al.today()
        info["总仓位"] = f"{st_['档位']}（上限 {st_['股票仓位上限']:.0%}）"
        both = st_["趋势"] and st_["流动性"]
        none = not st_["趋势"] and not st_["流动性"]
        if both or none:
            sig(S, "多" if both else "空", "PA",
                f"流动性 × 趋势：{'流动性扩张且大盘在 200 日线上方 → 持有股票' if both else '流动性收缩且大盘跌破 200 日线 → 防守'}（夏普和回撤优于 200 日线，但扣成本后没有明确跑赢固定 75% SPY，纸面跟踪中）")
    except Exception as e:  # noqa: BLE001
        info["总仓位"] = f"取不到：{str(e)[:60]}"
    try:
        from quant_lab.data import load_fred

        hy = load_fred("BAMLH0A0HYM2", (pd.Timestamp.today() - pd.Timedelta(days=120)).strftime("%Y-%m-%d")).dropna()
        ch = hy.iloc[-1] - hy.iloc[-21]
        info["高收益债利差"] = round(float(hy.iloc[-1]), 2)
        if ch > 0.4:
            sig(S, "空", "PA", f"高收益债利差一个月扩大 {ch:+.2f}（信用风险上升）")
        elif ch < -0.3:
            sig(S, "多", "PA", f"高收益债利差一个月收窄 {ch:+.2f}")
    except Exception:  # noqa: BLE001
        pass
    w3 = w3data()  # W3Data 三项信号（观察）：市场广度、ETF 风险预警
    b = w3.get("广度")
    if b:
        info["W3广度振荡器"] = b["振荡器"]  # 检验：对 SPY 5 日方向无增量 → 只显示，不出信号
        if b.get("站上200日比例") is not None:
            info["站上200日比例"] = b["站上200日比例"]
        if b.get("冲洗"):
            sig(S, "多", "PA", f"广度冲洗：只有 {b['站上200日比例']:.0%} 的标普成分站上 200 日线（#63 部分有效：之后 60/120 日明显更好）")
    rz = w3.get("共振", {})
    if rz.get("看多") is not None:
        info["共振"] = f"看多 {rz['看多']}/6，风险 {rz['风险']}/4"
        if rz["看多"] >= 4 and (rz["风险"] or 0) <= 1:
            sig(S, "多", "PA", f"多信号共振：看多 {rz['看多']}/6、风险 {rz['风险']}/4（阶段底部结构；#39 回测中）")
        elif (rz["风险"] or 0) >= 3:
            sig(S, "空", "PA", f"多信号共振：风险 {rz['风险']}/4（阶段顶部/防守；#39 回测中）")
    # ETF 风险预警：#59 检验无效（预警后大跌概率反而更低），不再出信号
    return info


def ea_block(tk, S, *, include_calendar=True):
    info = {}
    if include_calendar:
        try:
            import yfinance as yf

            cal = yf.Ticker(tk).calendar
            ed = cal.get("Earnings Date") if isinstance(cal, dict) else None
            if ed:
                d0 = pd.Timestamp(ed[0] if isinstance(ed, list) else ed)
                days = (d0 - pd.Timestamp.today().normalize()).days
                info["下次财报"] = str(d0.date())
                if 0 <= days <= 14:
                    sig(S, "中", "EA", f"{days} 天后发布财报，波动可能放大")
        except Exception:  # noqa: BLE001
            pass
    if os.getenv("SEC_USER_AGENT"):
        try:
            from quant_lab import sec_edgar as se

            tr = se.fetch_insider_trades(tk, max_filings=60)
            if len(tr):
                col = next((c for c in tr.columns if "date" in c.lower()), None)
                if col:
                    tr = tr[pd.to_datetime(tr[col]) >= pd.Timestamp.today() - pd.Timedelta(days=90)]
                code = next((c for c in tr.columns if "code" in c.lower()), None)
                if code is not None:
                    buys = (tr[code] == "P").sum()
                    sells = (tr[code] == "S").sum()
                    info["近90天内部人"] = f"公开市场买入 {buys} 笔、卖出 {sells} 笔"
                    if buys > 0:
                        sig(S, "多", "EA", f"近 90 天内部人公开市场买入 {buys} 笔")
        except Exception as e:  # noqa: BLE001
            info["内部人"] = f"取不到：{e}"
    return info


def model_block(tk, cutoff=None, archive=None):
    sp, cp = ROOT / "backtests" / "results" / "ml_v3_scores.csv.gz", ROOT / "backtests" / "results" / "calibration.csv"
    if not (sp.exists() and cp.exists()):
        return {}
    scores, c = archive if archive is not None else (
        pd.read_csv(sp, index_col=0, parse_dates=True), pd.read_csv(cp))
    scores = scores.sort_index().dropna(how="all")
    if cutoff is not None:
        scores = scores.loc[:pd.Timestamp(cutoff)]
    if scores.empty:
        return {}
    s = scores.iloc[-1].dropna()
    if tk not in s:
        return {}
    pct = s.rank(pct=True)[tk]
    q = int(min(5, max(1, np.ceil(pct * 5))))
    c = c[c["期间"].str.contains("验证")].set_index("档")
    if q not in c.index:
        return {}
    row = c.loc[q]
    return {"百分位": round(pct * 100), "档": q, "看多概率": float(row["跑赢概率"]),
            "上涨概率": float(row["上涨概率"]), "月数": int(row["月数"]), "归档评分日": scores.index[-1].date(),
            "状态": "冻结归档，下月同档历史样本比例，零票"}


def run(tk: str, card: dict | None, pa_info, pa_sigs):
    S = list(pa_sigs)
    secs = {}
    trade_day = None
    for name, fn in (("TA", lambda: ta_block(tk, S)), ):
        try:
            secs["TA"], d = fn()
            if not d.empty:
                trade_day = d.index[-1]
            secs["价位"] = levels_block(tk, d, S)
        except Exception as e:  # noqa: BLE001
            secs["TA"] = {"说明": f"失败：{e}"}
    for key, fn in (("MA", lambda: ma_block(tk, S, card, cutoff=trade_day)), ("SA", lambda: sa_block(tk, S, card)),
                    ("FA", lambda: fa_block(tk, S, card)), ("EA", lambda: ea_block(tk, S))):
        try:
            secs[key] = fn()
        except Exception as e:  # noqa: BLE001
            secs[key] = {"说明": f"失败：{e}"}
    secs["PA"] = pa_info
    mdl = model_block(tk)
    bull = [x for x in S if x["方向"] == "多"]
    bear = [x for x in S if x["方向"] == "空"]
    lean = verified_lean(S)
    px = secs.get("TA", {}).get("收盘", np.nan)
    L = [f"# {tk} 6A 多空清单（{pd.Timestamp.today().date()}，收盘 {px:.2f}）", "",
         f"**综合（只计已验证信号）：{lean}**", "",
         f"观察项：偏多 {len(bull)} 项、偏空 {len(bear)} 项（未通过回测，只描述现状，不构成方向）", ""]
    if mdl:
        L += [f"**模型**：全市场百分位 {mdl['百分位']}（第 {mdl['档']} 档）；历史上这一档下个月跑赢中位数的概率 {mdl['看多概率']:.1%}、上涨概率 {mdl['上涨概率']:.1%}。"
              + ("接近 50%，没有可靠方向。" if abs(mdl["看多概率"] - 0.5) < 0.02 else ""), ""]
    dims = {"FA": "基本面", "TA": "技术面", "MA": "资金面", "SA": "情绪面", "PA": "宏观政策", "EA": "事件"}
    for k, nm in dims.items():
        L.append(f"## {k} {nm}")
        items = [x for x in S if x["维度"] == k]
        for x in items:
            mark = "▲" if x["方向"] == "多" else "▼" if x["方向"] == "空" else "●"
            L.append(f"- {mark} {x['信号']}（{x['状态']}）")
        if not items:
            L.append("- 没有明显信号")
        extra = {a: b for a, b in (secs.get(k) or {}).items() if a not in ("收盘",)}
        if extra:
            L.append("- 数据：" + "；".join(f"{a} {b if not isinstance(b, float) else round(b, 3)}" for a, b in extra.items() if not isinstance(b, dict)))
        L.append("")
    lv = secs.get("价位", {})
    if lv:
        L.append("## 关键价位")
        L += [f"- 阻力 {p:.2f}（{s}）" for p, s in lv.get("阻力", [])]
        L += [f"- 支撑 {p:.2f}（{s}）" for p, s in lv.get("支撑", [])]
        atr = secs.get("TA", {}).get("ATR%")
        if atr:
            L.append(f"- 日均波动约 {atr:.1%}（ATR），止损距离可参考 1.5–2 倍")
        L.append("")
    L.append("不构成投资建议。")
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"{tk}.md").write_text("\n".join(L), encoding="utf-8")
    print("\n".join(L))
    return {"代码": tk, "收盘": px, "偏多信号": "；".join(x["信号"] for x in bull), "偏空信号": "；".join(x["信号"] for x in bear), "偏多项": len(bull), "偏空项": len(bear), "倾向": lean, **{f"模型{k}": v for k, v in mdl.items()}}


def main(tickers):
    from scripts.sixa_v2 import requested_reports

    requested_reports(tickers)


if __name__ == "__main__":
    main([a.upper() for a in sys.argv[1:]] or ["AAPL", "MSFT", "GOOGL", "AMZN", "META", "NVDA", "TSLA"])
