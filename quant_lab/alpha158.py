"""Qlib Alpha158 特征（按 Qlib 公开的表达式用 numpy 重写，不依赖 qlib 包）。

只在调仓日计算：对每个调仓日取过去 d 天的窗口（d ∈ 5/10/20/30/60），一次性向量化。
9 个 K 线形态 + 4 个价格位置 + 29 类滚动特征 × 5 个窗口 = 158 个。
VWAP 用 (高+低+收)/3 近似（免费日线没有真实 VWAP）。
"""
from __future__ import annotations

import numpy as np
import pandas as pd

WINDOWS = (5, 10, 20, 30, 60)
EPS = 1e-12


def _win(a: np.ndarray, pos: np.ndarray, w: int) -> np.ndarray:
    """a: (T, N)；返回 (R, w, N)，窗口以 pos 结尾（含）。不足的用 NaN。"""
    idx = pos[:, None] + np.arange(-w + 1, 1)[None, :]
    bad = idx < 0
    out = a[np.clip(idx, 0, None)]
    out[bad] = np.nan
    return out


def _nanargmax(x):
    y = np.where(np.isnan(x), -np.inf, x)
    r = np.argmax(y, axis=1).astype(float)
    r[np.all(np.isnan(x), axis=1)] = np.nan
    return r


def _nanargmin(x):
    y = np.where(np.isnan(x), np.inf, x)
    r = np.argmin(y, axis=1).astype(float)
    r[np.all(np.isnan(x), axis=1)] = np.nan
    return r


def _corr(x, y):
    xm, ym = x - np.nanmean(x, axis=1, keepdims=True), y - np.nanmean(y, axis=1, keepdims=True)
    num = np.nanmean(xm * ym, axis=1)
    den = np.sqrt(np.nanmean(xm ** 2, axis=1) * np.nanmean(ym ** 2, axis=1))
    with np.errstate(invalid="ignore", divide="ignore"):
        return num / den


def alpha158(open_: pd.DataFrame, high: pd.DataFrame, low: pd.DataFrame, close: pd.DataFrame,
             volume: pd.DataFrame, dates: pd.DatetimeIndex) -> dict[str, pd.DataFrame]:
    cols = close.columns
    idx = close.index
    O, H, L, C = (x.reindex(index=idx, columns=cols).to_numpy(float) for x in (open_, high, low, close))
    V = volume.reindex(index=idx, columns=cols).to_numpy(float)
    VW = (H + L + C) / 3
    pos = idx.searchsorted(pd.DatetimeIndex(dates), side="right") - 1
    ok = pos >= 0
    pos = np.where(ok, pos, 0)
    Ct = C[pos]
    out: dict[str, np.ndarray] = {}
    with np.errstate(invalid="ignore", divide="ignore"):
        o, h, l_, c = O[pos], H[pos], L[pos], Ct
        rng = h - l_ + EPS
        out["KMID"] = (c - o) / o
        out["KLEN"] = (h - l_) / o
        out["KMID2"] = (c - o) / rng
        out["KUP"] = (h - np.maximum(o, c)) / o
        out["KUP2"] = (h - np.maximum(o, c)) / rng
        out["KLOW"] = (np.minimum(o, c) - l_) / o
        out["KLOW2"] = (np.minimum(o, c) - l_) / rng
        out["KSFT"] = (2 * c - h - l_) / o
        out["KSFT2"] = (2 * c - h - l_) / rng
        out["OPEN0"], out["HIGH0"], out["LOW0"], out["VWAP0"] = o / c, h / c, l_ / c, VW[pos] / c

        Cprev = np.vstack([np.full((1, C.shape[1]), np.nan), C[:-1]])
        Vprev = np.vstack([np.full((1, V.shape[1]), np.nan), V[:-1]])
        dC = C - Cprev
        ret = C / Cprev
        lv = np.log(V + 1)
        dlv = np.log(V / Vprev + 1)
        absret_v = np.abs(ret - 1) * V
        dV = V - Vprev
        for d in WINDOWS:
            cw, hw, lw, vw = _win(C, pos, d), _win(H, pos, d), _win(L, pos, d), _win(V, pos, d)
            t = np.arange(1, d + 1, dtype=float)[None, :, None]
            tm = t.mean()
            cm = np.nanmean(cw, axis=1, keepdims=True)
            slope = np.nansum((t - tm) * (cw - cm), axis=1) / ((t - tm) ** 2).sum()
            fit_last = cm[:, 0] + slope * (d - tm)
            ss_res = np.nansum((cw - (cm + slope[:, None] * (t - tm))) ** 2, axis=1)
            ss_tot = np.nansum((cw - cm) ** 2, axis=1)
            hmax, lmin = np.nanmax(hw, axis=1), np.nanmin(lw, axis=1)
            ref = C[np.clip(pos - d, 0, None)]
            out[f"ROC{d}"] = ref / c
            out[f"MA{d}"] = cm[:, 0] / c
            out[f"STD{d}"] = np.nanstd(cw, axis=1) / c
            out[f"BETA{d}"] = slope / c
            out[f"RSQR{d}"] = 1 - ss_res / (ss_tot + EPS)
            out[f"RESI{d}"] = (c - fit_last) / c
            out[f"MAX{d}"] = hmax / c
            out[f"MIN{d}"] = lmin / c
            out[f"QTLU{d}"] = np.nanquantile(cw, 0.8, axis=1) / c
            out[f"QTLD{d}"] = np.nanquantile(cw, 0.2, axis=1) / c
            out[f"RANK{d}"] = (np.sum(cw <= c[:, None, :], axis=1) - 1) / np.maximum(1, np.sum(~np.isnan(cw), axis=1) - 1)
            out[f"RSV{d}"] = (c - lmin) / (hmax - lmin + EPS)
            imax, imin = _nanargmax(hw) + 1, _nanargmin(lw) + 1
            out[f"IMAX{d}"] = imax / d
            out[f"IMIN{d}"] = imin / d
            out[f"IMXD{d}"] = (imax - imin) / d
            out[f"CORR{d}"] = _corr(cw, _win(lv, pos, d))
            out[f"CORD{d}"] = _corr(_win(ret, pos, d), _win(dlv, pos, d))
            dcw = _win(dC, pos, d)
            up, dn = np.nanmean(dcw > 0, axis=1), np.nanmean(dcw < 0, axis=1)
            out[f"CNTP{d}"], out[f"CNTN{d}"], out[f"CNTD{d}"] = up, dn, up - dn
            absum = np.nansum(np.abs(dcw), axis=1) + EPS
            sp, sn = np.nansum(np.clip(dcw, 0, None), axis=1) / absum, np.nansum(np.clip(-dcw, 0, None), axis=1) / absum
            out[f"SUMP{d}"], out[f"SUMN{d}"], out[f"SUMD{d}"] = sp, sn, sp - sn
            vnow = V[pos] + EPS
            out[f"VMA{d}"] = np.nanmean(vw, axis=1) / vnow
            out[f"VSTD{d}"] = np.nanstd(vw, axis=1) / vnow
            aw = _win(absret_v, pos, d)
            out[f"WVMA{d}"] = np.nanstd(aw, axis=1) / (np.nanmean(aw, axis=1) + EPS)
            dvw = _win(dV, pos, d)
            vab = np.nansum(np.abs(dvw), axis=1) + EPS
            vp, vn = np.nansum(np.clip(dvw, 0, None), axis=1) / vab, np.nansum(np.clip(-dvw, 0, None), axis=1) / vab
            out[f"VSUMP{d}"], out[f"VSUMN{d}"], out[f"VSUMD{d}"] = vp, vn, vp - vn
    res = {}
    for k, v in out.items():
        v = np.where(np.isfinite(v), v, np.nan)
        v[~ok] = np.nan
        res[k] = pd.DataFrame(v, index=pd.DatetimeIndex(dates), columns=cols)
    return res
