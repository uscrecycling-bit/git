"""检验"阻力位 / 支撑位"是否真的有效。

做法（每只股票、每天，只用当时已知的数据）：
- 阻力测试：收盘在价位下方 1% 以内，且前 5 天收盘都低于价位 ×0.99（从下方靠近）。
  结果：之后 10 天内有没有收盘高于价位 ×1.01（突破）。
- 支撑测试：收盘在价位上方 1% 以内，且前 5 天收盘都高于价位 ×1.01（从上方靠近）。
  结果：之后 10 天内有没有收盘低于价位 ×0.99（跌破）。
- 对照（安慰剂）：把同一价位上下平移 3% 和 5% 当作"假价位"，按同样规则统计。
  真价位如果有效，突破 / 跌破率应明显低于假价位。

检验的价位（全部按当时可得数据计算）：
  50 日均线、200 日均线、52 周高点起的锚定 VWAP、52 周低点起的锚定 VWAP、
  近 60 天成交量最密集价位（POC）、整数关口（价格 >100 用 10 的倍数，30–100 用 5，<30 用 1）
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from numpy.lib.stride_tricks import sliding_window_view

SHIFTS = (-0.05, -0.03, 0.03, 0.05)


def anchored_vwap_rolling(close, high, low, vol, win: int = 252, which: str = "high") -> np.ndarray:
    tp = (high + low + close) / 3
    cpv = np.concatenate([[0], np.nancumsum(tp * vol)])
    cv = np.concatenate([[0], np.nancumsum(vol)])
    n = len(close)
    out = np.full(n, np.nan)
    if n < win:
        return out
    src = high if which == "high" else low
    w = sliding_window_view(src, win)
    arg = np.nanargmax(w, axis=1) if which == "high" else np.nanargmin(w, axis=1)
    t = np.arange(win - 1, n)
    a = t - (win - 1) + arg
    num = cpv[t + 1] - cpv[a]
    den = cv[t + 1] - cv[a]
    with np.errstate(invalid="ignore", divide="ignore"):
        out[win - 1:] = num / den
    return out


def poc_rolling(close, vol, win: int = 60, step: int = 5, bin_pct: float = 0.01) -> np.ndarray:
    n = len(close)
    out = np.full(n, np.nan)
    last = np.nan
    for t in range(win - 1, n):
        if (t - win + 1) % step == 0:
            c = close[t - win + 1: t + 1]
            v = vol[t - win + 1: t + 1]
            ok = np.isfinite(c) & np.isfinite(v)
            if ok.sum() > 20:
                lc = np.log(c[ok])
                bins = max(5, int((lc.max() - lc.min()) / bin_pct) + 1)
                h, e = np.histogram(lc, bins=bins, weights=v[ok])
                last = float(np.exp((e[h.argmax()] + e[h.argmax() + 1]) / 2))
        out[t] = last
    return out


def round_levels(close: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    unit = np.where(close > 100, 10.0, np.where(close > 30, 5.0, 1.0))
    above = np.ceil(close / unit) * unit
    below = np.floor(close / unit) * unit
    return above, below


def level_series(d: pd.DataFrame) -> dict[str, np.ndarray]:
    c, h, l, v = (d[k].to_numpy(float) for k in ("Close", "High", "Low", "Volume"))
    s = pd.Series(c)
    return {
        "50日均线": s.rolling(50).mean().to_numpy(),
        "200日均线": s.rolling(200).mean().to_numpy(),
        "VWAP自52周高点": anchored_vwap_rolling(c, h, l, v, which="high"),
        "VWAP自52周低点": anchored_vwap_rolling(c, h, l, v, which="low"),
        "60日POC": poc_rolling(c, v),
    }


def _events(close: np.ndarray, level: np.ndarray, side: str, horizon: int = 10, look: int = 5):
    """返回（测试次数, 突破次数, 测试后 10 日收益之和）。level 用测试当天的值（固定不变）。"""
    s = pd.Series(close)
    L = np.asarray(level, float)
    prev_max = s.shift(1).rolling(look).max().to_numpy()
    prev_min = s.shift(1).rolling(look).min().to_numpy()
    fut_max = s[::-1].rolling(horizon).max()[::-1].shift(-1).to_numpy()
    fut_min = s[::-1].rolling(horizon).min()[::-1].shift(-1).to_numpy()
    fut_ret = (s.shift(-horizon) / s - 1).to_numpy()
    with np.errstate(invalid="ignore"):
        ok = np.isfinite(L) & (L > 0) & np.isfinite(fut_ret)
        if side == "res":
            ev = ok & (close >= L * 0.99) & (close < L) & (prev_max < L * 0.99)
            hit = fut_max > L * 1.01
        else:
            ev = ok & (close > L) & (close <= L * 1.01) & (prev_min > L * 1.01)
            hit = fut_min < L * 0.99
    n = int(ev.sum())
    return n, int((ev & hit).sum()), (float(np.nanmean(fut_ret[ev])) if n else np.nan)


def test_stock(d: pd.DataFrame) -> list[dict]:
    c = d["Close"].to_numpy(float)
    rows = []
    levels = level_series(d)
    ra, rb = round_levels(c)
    # 整数关口：阻力用"上方最近整数"，支撑用"下方最近整数"；对照用半个单位处
    unit = np.where(c > 100, 10.0, np.where(c > 30, 5.0, 1.0))
    for side in ("res", "sup"):
        for name, L in levels.items():
            n, b, r = _events(c, L, side)
            rows.append({"价位": name, "方向": side, "类型": "真", "次数": n, "突破": b, "收益": r})
            pn = pb = 0
            for s in SHIFTS:
                n2, b2, _ = _events(c, L * (1 + s), side)
                pn += n2
                pb += b2
            rows.append({"价位": name, "方向": side, "类型": "假", "次数": pn, "突破": pb, "收益": np.nan})
        # 整数关口：把"整数"定义为当天固定的价位，用前一天的值避免当天自适应
        Lr = pd.Series(ra if side == "res" else rb).shift(1).to_numpy()
        n, b, r = _events(c, Lr, side)
        rows.append({"价位": "整数关口", "方向": side, "类型": "真", "次数": n, "突破": b, "收益": r})
        Lh = Lr + (unit / 2) * (1 if side == "res" else -1)
        n2, b2, _ = _events(c, Lh, side)
        rows.append({"价位": "整数关口", "方向": side, "类型": "假", "次数": n2, "突破": b2, "收益": np.nan})
    return rows


def summarize(per_stock: pd.DataFrame) -> pd.DataFrame:
    """按价位 × 方向汇总：真 / 假突破率、差值、跨股票配对 t 值。"""
    out = []
    for (lv, side), g in per_stock.groupby(["价位", "方向"]):
        real = g[g["类型"] == "真"].set_index("股票")
        fake = g[g["类型"] == "假"].set_index("股票")
        n_r, b_r = real["次数"].sum(), real["突破"].sum()
        n_f, b_f = fake["次数"].sum(), fake["突破"].sum()
        both = real.join(fake, lsuffix="_r", rsuffix="_f")
        both = both[(both["次数_r"] >= 3) & (both["次数_f"] >= 3)]
        diff = both["突破_r"] / both["次数_r"] - both["突破_f"] / both["次数_f"]
        t = diff.mean() / (diff.std(ddof=1) / np.sqrt(len(diff))) if len(diff) > 5 and diff.std() > 0 else np.nan
        out.append({"价位": lv, "方向": "阻力（从下靠近）" if side == "res" else "支撑（从上靠近）",
                    "测试次数": int(n_r), "真价位突破率": b_r / n_r if n_r else np.nan,
                    "假价位突破率": b_f / n_f if n_f else np.nan,
                    "差值": (b_r / n_r - b_f / n_f) if n_r and n_f else np.nan,
                    "股票数": len(diff), "配对t值": t, "测试后10日平均收益": real["收益"].mean()})
    return pd.DataFrame(out)
