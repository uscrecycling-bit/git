"""横截面因子统计（MRE，任务 42）。输入都是宽表：行 = 日期，列 = 股票。

信息系数 IC
  每个日期 t，取因子 f_{t,i} 与未来收益 r_{t,i} 都有值的股票（≥ min_n 只）：
  Pearson IC_t = corr(f_t, r_t)；Spearman IC_t = corr(rank(f_t), rank(r_t))（平均秩处理并列）。
  注意：r_{t,i} 必须是 t 日收盘信号之后的收益（统一口径：t+1 开盘起算），由调用者对齐。

IC 汇总：mean(IC)、std(IC)（ddof=1）、ICIR = mean/std、Newey–West t（重叠持有期时 lags ≥ 持有期−1）。
IC 衰减：同一因子对不同持有期 h 的未来收益分别算 mean IC，得到 IC(h)。

分组收益：每日按因子分 q 组（按秩等分，组 1 最低），组内等权平均未来收益，再对日期取均值。
  单调性：Spearman(组号, 组均值收益)；以及相邻组递增比例。多空 = 组 q − 组 1（逐日）。

换手率：组 g 的成员集合 S_t，换手_t = 1 − |S_t ∩ S_{t−1}| / |S_{t−1}|（等权组合单边换手的成员近似）。
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from quant_lab.mre.timeseries import newey_west, nw_auto_lags


def _align(factor: pd.DataFrame, fwd: pd.DataFrame):
    f, r = factor.align(fwd, join="inner")
    return f.astype(float), r.astype(float)


def ic_series(factor: pd.DataFrame, fwd: pd.DataFrame, method: str = "spearman", min_n: int = 5) -> pd.Series:
    """逐日 IC。method = "spearman" 或 "pearson"。有效股票少于 min_n 的日期为 NaN。"""
    if method not in ("spearman", "pearson"):
        raise ValueError("method must be spearman or pearson")
    f, r = _align(factor, fwd)
    ok = f.notna() & r.notna()
    f, r = f.where(ok), r.where(ok)
    if method == "spearman":
        f, r = f.rank(axis=1), r.rank(axis=1)
    fc = f.sub(f.mean(axis=1), axis=0)
    rc = r.sub(r.mean(axis=1), axis=0)
    num = (fc * rc).sum(axis=1)
    den = np.sqrt((fc ** 2).sum(axis=1) * (rc ** 2).sum(axis=1))
    ic = num / den.replace(0, np.nan)
    ic[ok.sum(axis=1) < min_n] = np.nan
    return ic.rename("IC")


def ic_summary(ic: pd.Series, lags: int | None = None) -> dict:
    """mean、std、ICIR、命中率（IC>0 比例）、NW t / p、n。"""
    x = pd.Series(ic, dtype=float).dropna()
    nw = newey_west(x, lags)
    sd = float(x.std(ddof=1)) if len(x) > 1 else float("nan")
    return {"n": int(len(x)), "mean": nw["mean"], "std": sd,
            "icir": nw["mean"] / sd if sd and np.isfinite(sd) and sd > 0 else float("nan"),
            "hit": float((x > 0).mean()) if len(x) else float("nan"),
            "nw_t": nw["t"], "p": nw["p"], "lags": nw["lags"]}


def ic_decay(factor: pd.DataFrame, fwd_by_h: dict, method: str = "spearman", min_n: int = 5) -> pd.DataFrame:
    """fwd_by_h = {持有期: 未来收益宽表}。返回每个持有期的 IC 汇总（NW 滞后取 h−1，至少自动值）。"""
    rows = []
    for h, fwd in fwd_by_h.items():
        ic = ic_series(factor, fwd, method, min_n)
        n = int(ic.notna().sum())
        lags = max(int(h) - 1, nw_auto_lags(n)) if isinstance(h, (int, np.integer)) else None
        rows.append({"持有期": h, **ic_summary(ic, lags)})
    return pd.DataFrame(rows).set_index("持有期")


def quantile_labels(factor: pd.DataFrame, q: int = 5, min_n: int | None = None) -> pd.DataFrame:
    """逐日按秩等分成 1..q 组（并列取平均秩）。有效股票少于 max(q, min_n) 的日期全 NaN。"""
    need = max(q, min_n or q)
    pct = factor.rank(axis=1, method="average", pct=True)
    lab = np.ceil(pct * q - 1e-9).clip(1, q)  # 减一个极小量，防止 0.2×5 这类浮点误差跳到下一组
    lab[factor.notna().sum(axis=1) < need] = np.nan
    return lab


def quantile_returns(factor: pd.DataFrame, fwd: pd.DataFrame, q: int = 5, min_n: int | None = None) -> pd.DataFrame:
    """逐日各组等权平均未来收益，列 = 1..q，另加“多空” = q − 1。"""
    f, r = _align(factor, fwd)
    f = f.where(r.notna())
    lab = quantile_labels(f, q, min_n)
    out = pd.DataFrame({g: r.where(lab == g).mean(axis=1) for g in range(1, q + 1)})
    out["多空"] = out[q] - out[1]
    return out


def monotonicity(group_means) -> dict:
    """组均值收益（按组号从低到高）：Spearman(组号, 收益) 与相邻递增比例。"""
    m = np.asarray(group_means, dtype=float)
    m = m[np.isfinite(m)]
    if len(m) < 2:
        return {"spearman": float("nan"), "up_share": float("nan")}
    rho = spearmanr(np.arange(len(m)), m).statistic if len(m) > 2 else float(np.sign(m[1] - m[0]))
    return {"spearman": float(rho), "up_share": float((np.diff(m) > 0).mean())}


def turnover(factor: pd.DataFrame, q: int = 5, group: int | None = None, min_n: int | None = None) -> pd.Series:
    """某组（默认最高组 q）逐日成员换手：1 − |S_t ∩ S_{t−1}| / |S_{t−1}|。第一天为 NaN。"""
    g = q if group is None else group
    lab = quantile_labels(factor, q, min_n)
    members = [set(row.index[row == g]) for _, row in lab.iterrows()]
    vals = [np.nan]
    for prev, cur in zip(members[:-1], members[1:]):
        vals.append(1 - len(prev & cur) / len(prev) if prev else np.nan)
    return pd.Series(vals, index=lab.index, name="换手")
