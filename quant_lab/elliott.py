"""艾略特波浪（Elliott Wave）量化计数 —— 规则化、无未来数据。

波浪划分本来有主观成分；这里用固定规则把它变成可回测的模型：
1. 拐点：ATR ZigZag。上升段记录最高价，当最低价回落到 最高价 − k×ATR20 时，确认前一个高点为拐点
   （确认日 = 回落当天，只用当天及以前的数据，不会事后改写）。下降段对称。
2. 锚点：近 lookback 个交易日内已确认的最低点和最高点，哪个在前就从哪个开始数。
   低点在前 → 上升计数（U）；高点在前 → 下降计数（D）。
3. 从锚点起，按顺序给每一段编号 1、2、3、4、5、A、B、C，C 之后重新从 1 开始，并检查三条铁律：
   - 浪 2 不跌破浪 1 起点（跌破 → 从新低重新计数）
   - 浪 3 必须超过浪 1 终点（否则记“弱”）
   - 浪 4 不进入浪 1 的价格区间（重叠记“弱”）
4. 标签格式仿用户 Dashboard：UW3D5 = 上升计数、第 3 浪、该浪第 5 个交易日；
   provisional = 当前这一浪还没被反向拐点确认；weak = 违反铁律。
"""
from __future__ import annotations

import numpy as np
import pandas as pd

WAVES = ["1", "2", "3", "4", "5", "A", "B", "C"]


def atr(d: pd.DataFrame, n: int = 20) -> pd.Series:
    pc = d["Close"].shift()
    tr = pd.concat([d["High"] - d["Low"], (d["High"] - pc).abs(), (d["Low"] - pc).abs()], axis=1).max(axis=1)
    return tr.ewm(alpha=1 / n, adjust=False, min_periods=n).mean()


def zigzag(d: pd.DataFrame, k: float = 3.0) -> pd.DataFrame:
    """返回拐点表：pos（拐点所在行）、price、kind（H/L）、confirm（确认所在行）。"""
    h, l = d["High"].to_numpy(), d["Low"].to_numpy()
    a = atr(d).to_numpy()
    piv = []
    start = int(np.argmax(~np.isnan(a))) if np.any(~np.isnan(a)) else len(d)
    if start >= len(d):
        return pd.DataFrame(columns=["pos", "price", "kind", "confirm"])
    up = True
    ext_i, ext_p = start, h[start]
    lo_i, lo_p = start, l[start]
    # 先确定初始方向：先出现 k×ATR 的那一边
    for i in range(start + 1, len(d)):
        if h[i] > ext_p:
            ext_i, ext_p = i, h[i]
        if l[i] < lo_p:
            lo_i, lo_p = i, l[i]
        if ext_p - l[i] >= k * a[i] and ext_i < i:
            up = False
            piv.append((ext_i, ext_p, "H", i))
            ext_i, ext_p = i, l[i]
            break
        if h[i] - lo_p >= k * a[i] and lo_i < i:
            up = True
            piv.append((lo_i, lo_p, "L", i))
            ext_i, ext_p = i, h[i]
            break
    else:
        return pd.DataFrame(columns=["pos", "price", "kind", "confirm"])
    for j in range(i + 1, len(d)):
        if up:
            if h[j] > ext_p:
                ext_i, ext_p = j, h[j]
            elif ext_p - l[j] >= k * a[j]:
                piv.append((ext_i, ext_p, "H", j))
                up, ext_i, ext_p = False, j, l[j]
        else:
            if l[j] < ext_p:
                ext_i, ext_p = j, l[j]
            elif h[j] - ext_p >= k * a[j]:
                piv.append((ext_i, ext_p, "L", j))
                up, ext_i, ext_p = True, j, h[j]
    return pd.DataFrame(piv, columns=["pos", "price", "kind", "confirm"])


def count_at(piv: pd.DataFrame, t: int, h: np.ndarray, l: np.ndarray, lookback: int = 250,
             c: np.ndarray | None = None, a: np.ndarray | None = None, k_prov: float = 1.5) -> dict:
    """只用第 t 行收盘前确认的拐点 + 当前未确认的一段，给出第 t 天的波浪标签。"""
    p = piv[piv["confirm"] <= t]
    p = p[p["pos"] >= t - lookback]
    if len(p) < 1:
        return {"dir": "", "wave": "", "start": np.nan, "weak": False, "provisional": True, "label": ""}
    last = p.iloc[-1]
    # 当前未确认的一段：从最后一个拐点到 t 的极值
    seg = slice(int(last["pos"]) + 1, t + 1)
    if last["kind"] == "L":
        run = (int(last["pos"]) + 1 + int(np.argmax(h[seg])), float(np.max(h[seg])), "H") if t > last["pos"] else None
    else:
        run = (int(last["pos"]) + 1 + int(np.argmin(l[seg])), float(np.min(l[seg])), "L") if t > last["pos"] else None
    pts = [(int(r.pos), float(r.price), r.kind) for r in p.itertuples()]
    if run:
        pts.append(run)
    # 提前反转（provisional）：当前一段的极值已过去、收盘反向走了 ≥ k_prov×ATR，就先把它当作新一浪
    early = False
    if run and c is not None and a is not None and run[0] < t and not np.isnan(a[t]):
        if (run[2] == "H" and run[1] - c[t] >= k_prov * a[t]) or (run[2] == "L" and c[t] - run[1] >= k_prov * a[t]):
            pts.append((t, float(c[t]), "L" if run[2] == "H" else "H"))
            early = True
    conf = [(int(r.pos), float(r.price), r.kind) for r in p.itertuples()]  # 锚点只从已确认拐点里选
    lows = [x for x in conf if x[2] == "L"]
    highs = [x for x in conf if x[2] == "H"]
    if not lows or not highs:
        return {"dir": "", "wave": "", "start": np.nan, "weak": False, "provisional": True, "label": ""}
    lo = min(lows, key=lambda x: (x[1], -x[0]))
    hi = max(highs, key=lambda x: (x[1], x[0]))
    upc = lo[0] < hi[0]  # 低点在前、高点在后 = 这段时间是上升结构，从低点数起
    anchor = lo if upc else hi
    seq = [x for x in pts if x[0] >= anchor[0]]
    sgn = 1 if upc else -1
    wave_i, weak, w1 = 0, False, None
    origin = anchor
    for k in range(1, len(seq)):
        prev, cur = seq[k - 1], seq[k]
        lab = WAVES[wave_i % 8]
        if lab == "1":
            w1 = (origin[1], cur[1])
            weak = False
        elif lab == "3" and w1 and sgn * (cur[1] - w1[1]) <= 0 and k < len(seq) - 1:
            weak = True
        elif lab == "4" and w1 and sgn * (cur[1] - w1[1]) <= 0 and k < len(seq) - 1:
            weak = True
        if k < len(seq) - 1:
            wave_i += 1
            if WAVES[wave_i % 8] == "1":  # C 结束，从 C 的终点重新数
                origin = cur
    lab = WAVES[wave_i % 8]
    start = seq[-2][0] if len(seq) >= 2 else anchor[0]
    # 当前浪若是 3 而还没超过浪 1 终点 → 仍是 provisional
    beyond_w1 = bool(w1 and lab == "3" and sgn * (seq[-1][1] - w1[1]) > 0)
    return {"dir": "U" if upc else "D", "wave": lab, "start": start, "weak": weak,
            "provisional": run is not None, "early": early, "w1_end": w1[1] if w1 else np.nan, "beyond_w1": beyond_w1,
            "label": f"{'U' if upc else 'D'}W{lab}D{t - start}"}


def label_series(d: pd.DataFrame, k: float = 3.0, every: int = 1) -> pd.DataFrame:
    d = d[["Open", "High", "Low", "Close"]].dropna()
    piv = zigzag(d, k)
    h, l, c = d["High"].to_numpy(), d["Low"].to_numpy(), d["Close"].to_numpy()
    a = atr(d).to_numpy()
    rows = []
    for t in range(0, len(d), every):
        r = count_at(piv, t, h, l, c=c, a=a)
        r["date"] = d.index[t]
        rows.append(r)
    return pd.DataFrame(rows).set_index("date")
