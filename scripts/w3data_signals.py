"""W3Data 三项信号的每日读数（Codex PR #5/#6/#7 的研究口径），写 data/w3data/latest.json 供 6A 多空清单使用：
  1 市场广度（PA）：标普当前成分 McClellan 19/39 振荡器与当日涨跌家数比
  2 ETF 风险预警（SA·大盘）：反向 / VIX 类 ETF 进入“20 日涨幅 + 资金流”热门前 10，且 SPY 离 52 周高点 3% 内
  3 恐惧 + 价值 + 质量（FA+SA·个股）：恐惧分最低 20%、盈利收益率和毛利/资产都在前 50%（每周五或缺文件时重算，需 SEC_USER_AGENT）
三项都还在回测中，状态一律“观察”，不进入已验证计分。不构成投资建议。"""
from __future__ import annotations

import importlib.util
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "examples"))
from quant_lab import breadth_divergence, indicators, resonance, reversal, sixa  # noqa: E402
from quant_lab import pro_model as pm  # noqa: E402
from quant_lab import signals as sg  # noqa: E402

OUT = ROOT / "data" / "w3data"


def load(name, file):
    spec = importlib.util.spec_from_file_location(name, ROOT / "examples" / file)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def fear_score(c: pd.DataFrame) -> pd.Series:
    """35 号的恐惧分（0–100，越低越恐惧）：52 周位置、RSI、相对 200 日线、20 日涨幅，各取横截面分位后平均。"""
    hi, lo = c.rolling(252, min_periods=200).max(), c.rolling(252, min_periods=200).min()
    parts = [((c - lo) / (hi - lo).replace(0, np.nan)).iloc[-1], c.apply(indicators.rsi).iloc[-1],
             (c / c.rolling(200, min_periods=150).mean()).iloc[-1], (c / c.shift(20) - 1).iloc[-1]]
    return pd.concat([p.rank(pct=True) for p in parts], axis=1).mean(axis=1, skipna=False) * 100


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    prev = json.loads((OUT / "latest.json").read_text(encoding="utf-8")) if (OUT / "latest.json").exists() else {}
    st = (pd.Timestamp.today() - pd.Timedelta(days=420)).strftime("%Y-%m-%d")
    uni = pm.load_universe()["yf"].tolist()
    e34 = load("e34", "34_etf_risk_warning.py")
    roster, historical = None, set()
    if pm.price_source().startswith("alpaca"):
        roster = load("he", "18_honest_eval.py").load_members()
        if roster is not None and not roster.empty:
            roster = roster.sort_index()
            first = max(0, roster.index.searchsorted(pd.Timestamp(st), side="right") - 1)
            historical = set().union(*roster["set"].iloc[first:])
    px = pm.download_prices(sorted(set(uni) | set(e34.RISK) | set(e34.OTHER) | historical), st)
    now = pd.Timestamp.now(tz="America/New_York")
    cut = now.normalize().tz_localize(None) + (pd.Timedelta(days=1) if now.hour * 60 + now.minute >= 16 * 60 + 15 else pd.Timedelta(0))
    px = {k: v.loc[v.index < cut] for k, v in px.items()}  # 只用已收盘的日线（16:15 美东之后包含当天）
    c = px["Close"]
    day = c.index[-1]
    res = {"日期": f"{day:%Y-%m-%d}", "状态": "观察（回测中）"}

    # 1 市场广度
    cols = [t for t in uni if t in c.columns]
    members = pd.DataFrame(True, index=c.index, columns=cols)
    raw = px.get("RawClose", c)[cols]
    br = reversal.mcclellan_breadth(raw, members).dropna()
    if len(br):
        o_now, o_5 = float(br["oscillator"].iloc[-1]), float(br["oscillator"].iloc[-6]) if len(br) > 5 else np.nan
        res["广度"] = {"振荡器": round(o_now, 4), "5日前": round(o_5, 4), "当日涨跌比": round(float(br["breadth"].iloc[-1]), 3),
                     "覆盖率": round(float(br["coverage"].iloc[-1]), 3),
                     "判断": "多" if o_now > 0 and o_now > o_5 else "空" if o_now < 0 and o_now < o_5 else "中性"}
    sma = c[cols].rolling(200, min_periods=150).mean()
    has = sma.iloc[-1].notna() & c[cols].iloc[-1].notna()
    above = float((c[cols].iloc[-1][has] > sma.iloc[-1][has]).mean()) if has.any() else float("nan")
    res.setdefault("广度", {})["站上200日比例"] = round(above, 3)
    res["广度"]["冲洗"] = bool(above <= 0.20)
    divergence = {"status": "missing"}
    if historical:
        snapshots = roster.copy()
        snapshots.index += pd.Timedelta(days=1)
        stock_names = sorted(historical - {"SPY"})
        spy = c["SPY"].dropna()
        matrix = px.get("RawClose", c).reindex(index=spy.index, columns=stock_names)
        mask_fn = load("breadth_market", "43_breadth_market.py").member_mask
        mask = mask_fn(snapshots, matrix.index, stock_names)
        divergence = breadth_divergence.latest(spy, breadth_divergence.measures(matrix, mask), day)
        i = snapshots.index.searchsorted(spy.index[-1], side="right") - 1
        if i >= 0:
            divergence["roster_as_of"] = roster.index[i].date().isoformat()
    res["广度"]["背离"] = sixa.clean(divergence)

    # 2 ETF 风险预警
    etf = [t for t in e34.RISK + e34.OTHER if t in c.columns]
    top = e34.rank_etfs({k: px[k][etf] for k in ("High", "Low", "Close", "Volume")})
    last = top.iloc[-1]
    on = lambda t: t in last.index and not pd.isna(last[t]) and bool(last[t])  # noqa: E731
    risk_in = [t for t in e34.RISK if on(t)]
    spy = c["SPY"].dropna()
    near_high = bool(spy.iloc[-1] >= 0.97 * spy.rolling(252, min_periods=200).max().iloc[-1])
    res["ETF预警"] = {"热门前10里反向/VIX类": risk_in, "SPY离52周高点3%内": near_high,
                    "预警": bool(risk_in) and near_high, "前10": [t for t in last.index if on(t)]}

    # 3 恐惧 + 价值 + 质量（每周五或首次）
    fg = fear_score(c[cols]).dropna()
    res["恐惧分"] = {t: round(float(v), 1) for t, v in fg.items()}
    redo = day.weekday() == 4 or "恐惧价值质量" not in prev or os.getenv("FORCE_FEAR") == "1"
    if redo and os.getenv("SEC_USER_AGENT"):
        f19 = load("f19", "19_fundamental_factors.py")
        _, panels = f19.fundamental_panels({"rebal": pd.DatetimeIndex([day]), "cols": pd.Index(cols), "raw_close": raw})
        v = panels["盈利收益率"].iloc[-1].rank(pct=True)
        q = panels["盈利能力"].iloc[-1].rank(pct=True)
        fear = fg <= fg.quantile(0.2)
        pick = fear & (v.reindex(fg.index) >= 0.5) & (q.reindex(fg.index) >= 0.5)
        res["恐惧价值质量"] = {"计算日": f"{day:%Y-%m-%d}", "名单": sorted(fg[pick].sort_values().index.tolist()),
                          "状态": "无效（#60：恐惧在价值之外是负增量，验证期 p=0.03），只展示不计分"}
        # 价值因子（盈利收益率前 20%）：#32/#33/#35 两期同向、验证期 t 2.0–3.8 → 有效（持有 6–12 个月）
        top = panels["盈利收益率"].iloc[-1].dropna()
        picked = top[top >= top.quantile(0.8)]
        res["价值前20"] = {"计算日": f"{day:%Y-%m-%d}", "名单": sorted(picked.index.tolist()),
                         "盈利收益率": {t: round(float(picked[t]), 6) for t in picked.index}}
        # 好公司（选股池“基本面好”，用户 2026-12-05：价值投资角度选基本面好的股票；巴菲特 / AQR = 便宜 + 质量）：
        # 盈利收益率 ≥ 60% 分位（便宜）且 盈利能力 ≥ 50%（毛利 / 总资产高）且 应计质量 ≥ 40%（利润有现金支撑）。💭 观察
        acc = panels["应计质量"].iloc[-1].rank(pct=True)
        good = (v >= 0.6) & (q.reindex(v.index) >= 0.5) & (acc.reindex(v.index) >= 0.4)
        res["好公司"] = {"计算日": f"{day:%Y-%m-%d}", "名单": sorted(good[good].index.tolist()),
                       "规则": "盈利收益率 ≥60% 分位 + 盈利能力 ≥50% + 应计质量 ≥40%（SEC 按申报日）",
                       "分数": {t: {"便宜": round(float(v.get(t, np.nan)), 2), "盈利能力": round(float(q.get(t, np.nan)), 2),
                                  "应计质量": round(float(acc.get(t, np.nan)), 2)} for t in good[good].index}}
    else:
        for k in ("恐惧价值质量", "价值前20", "好公司"):
            if k in prev:
                res[k] = prev[k]

    # 4 多信号共振（quant_lab/resonance.py，#39 回测中）
    try:
        from quant_lab import free_data as fd
        from quant_lab.data import load_fred

        ms = (pd.Timestamp.today() - pd.Timedelta(days=1300)).strftime("%Y-%m-%d")
        spy_l = pm.download_prices(["SPY"], ms)["Close"]["SPY"].dropna()
        spy_l = spy_l.loc[spy_l.index < cut]
        cot = fd.cot_tff("ES", (pd.Timestamp.today() - pd.Timedelta(days=1500)).strftime("%Y-%m-%d"))
        try:
            baa = load_fred("BAA10Y", ms)
        except Exception:  # noqa: BLE001
            baa = None
        rs = resonance.signals(spy_l, load_fred("VIXCLS", ms), load_fred("VXVCLS", ms), cot,
                               fd.liquidity(ms)["净流动性"], baa)
        row = rs.iloc[-1]
        res["共振"] = {"看多": None if pd.isna(row["看多共振"]) else int(row["看多共振"]),
                     "风险": None if pd.isna(row["风险共振"]) else int(row["风险共振"]),
                     "明细": {k: (None if pd.isna(v) else int(v)) for k, v in row.items() if k[0] in "BR"}}
        if baa is None:
            res["共振"]["缺项"] = ["Baa利差"]
    except Exception as ex:  # noqa: BLE001
        res["共振"] = {"说明": f"计算失败：{str(ex)[:80]}"}

    (OUT / "latest.json").write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")

    # 统一信号（观察）
    b = res.get("广度", {})
    div = b.get("背离", {})
    # W3Data 指标全部保留（用户要求）：按检验状态写入，无效的 0 票但继续纸面跟踪
    sg.write("W3广度", [{"代码": "SPY", "方向": b.get("判断", "中性"), "强度": 50, "止损": "", "状态": "无效"}] if b else [], day)
    e = res["ETF预警"]

    fv = res.get("恐惧价值质量", {}).get("名单", [])
    vl = res.get("价值前20", {}).get("名单", [])
    e_ = res["ETF预警"]
    sg.write("W3ETF预警", [{"代码": "SPY", "方向": "空" if e_["预警"] else "中性", "强度": 60 if e_["预警"] else 0, "止损": "", "状态": "无效"}], day)
    sg.write("W3恐惧价值质量", [{"代码": t, "方向": "多", "强度": 55, "止损": "", "状态": "无效"} for t in fv], day)
    sg.write("价值因子", [{"代码": t, "方向": "多", "强度": 60, "止损": "", "状态": "有效"} for t in vl], day)
    yields = res.get("价值前20", {}).get("盈利收益率") or {}
    if yields:
        from quant_lab.unified_model.scoring import write_value_metrics
        write_value_metrics({t: float(yields[t]) for t in vl if t in yields}, day)

    rz = res.get("共振", {})
    rz_b_total = sum(1 for k in rz.get("明细", {}) if k.startswith("B")) or 6
    rz_r_total = sum(1 for k in rz.get("明细", {}) if k.startswith("R")) or 4
    if rz.get("看多") is not None:
        d = "多" if rz["看多"] >= 4 and (rz["风险"] or 0) <= 1 else "空" if (rz["风险"] or 0) >= 3 else "中性"
        sg.write("共振", [{"代码": "SPY", "方向": d, "强度": int(rz["看多"] * 100 / rz_b_total), "止损": "", "状态": "观察"}], day)
    L = [f"# W3Data 三项信号（{res['日期']} 收盘）", "", "**检验结果（2026-12-04）**：广度振荡器对 SPY 5 日方向无增量；ETF 风险预警无效；“恐惧+价值+质量”里恐惧是负增量（只展示）；**价值因子有效**（6–12 个月，见名单）。", "",
         "## 1 市场广度（McClellan 19/39，标普当前成分）"]
    L += [f"- 振荡器 {b['振荡器']:+.4f}（5 天前 {b['5日前']:+.4f}），当日涨跌比 {b['当日涨跌比']:+.2f}，覆盖 {b['覆盖率']:.0%} → {b['判断']}（5 日方向无增量，只展示）",
          f"- 站上 200 日线比例 **{b.get('站上200日比例', float('nan')):.0%}**；≤20% = 广度冲洗（🟡 部分有效的底部区，#63）→ {'⚠️ 冲洗中，逆向偏多' if b.get('冲洗') else '未冲洗'}"] if b else ["- 数据不足"]
    if div.get("condition"):
        detail = "，".join(f"{label}{div[key]['finding']}" for key, label in
                         (("above_200d", "200 日线广度"), ("mcclellan", "McClellan")) if key in div)
        L.append(f"- 63 日价格极值观察（时点成分） {div['condition']}" + (f"，{detail}" if detail else ""))
    L += ["", "## 2 ETF 风险预警",
          f"- 热门前 10：{'、'.join(e['前10'])}",
          f"- 其中反向/VIX 类：{'、'.join(e['热门前10里反向/VIX类']) or '无'}；SPY 离 52 周高点 3% 内：{'是' if e['SPY离52周高点3%内'] else '否'}",
          f"- **{'⚠️ 预警' if e['预警'] else '无预警'}**", "",
          f"## 3 恐惧 + 价值 + 质量（{res.get('恐惧价值质量', {}).get('计算日', '未计算')}）",
          f"- 名单（{len(fv)} 只，⚠️ 检验无效，仅供参考）：{'、'.join(fv) or '无'}", "",
          f"## ✅ 价值因子：盈利收益率前 20%（{res.get('价值前20', {}).get('计算日', '未计算')}，持有 6–12 个月）",
          f"- {len(vl)} 只：{'、'.join(vl) or '无'}", "",
          "## 4 多信号共振（6 看多 + 4 风险，阶段底部/顶部）",
          (f"- 看多 **{rz['看多']}/{rz_b_total}**、风险 **{rz['风险']}/{rz_r_total}**；亮灯：" + "、".join(k for k, v in rz["明细"].items() if v == 1)
           + (f"（缺项：{'、'.join(rz['缺项'])}）" if rz.get("缺项") else "")
           if rz.get("看多") is not None else f"- {rz.get('说明', '数据不足')}"),
          "- 读法：看多 ≥4 且风险 ≤1 偏多；风险 ≥3 偏防守（#39 回测中，未验证）", "",
          "这些信号同时写进 6A 多空清单（PA / SA / FA 维度，标“观察”）和 data/signals/。不构成投资建议。"]
    (ROOT / "shared" / "W3Data信号.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
