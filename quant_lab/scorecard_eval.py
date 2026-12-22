"""模型成绩单的打分口径（纯函数，可测试；scripts/model_scorecard.py 调用）。

2026-12-22 用户批准重做。旧口径的问题：同一只股票每天重复记数、所有模型都按 5 / 20 日打分、只和 SPY 比。
新口径（写死，不调参）：
  1. 去重：同一模型、同一股票、同一方向，在持有期内只算第一次；方向改变算新的一次。
  2. 持有期：按模型本来的用法（HOLD_DAYS），不再统一 20 日。
  3. 基准：个股同时比 SPY 和“等权股票池”（信号日当时 20 日均成交额 ≥ 2,000 万美元）；大盘 ETF 用绝对收益。
  4. 成本：信号每边扣 0.10%。
  5. 显著性：按“入场时间窗口”（每窗 = 一个持有期）先求平均，再对窗口算 Newey–West t（滞后 1）。
     同一窗口里 90 只股票只算 1 个独立样本，不会因为股票多就误判。"""
from __future__ import annotations

import numpy as np
import pandas as pd

from quant_lab.backtest_utils import newey_west_t

INDEX = {"SPY", "QQQ", "IWM", "DIA"}
DEFAULT_HOLD = 20
# 价值因子按 6–12 个月验证（shared/研究/回测结果-2026-12-04.md #58）；这里取下限 6 个月。
# 统一模型唯一有权重的选股信号是价值因子；“大师-*”是低频基本面选股，同样不能用 20 日评判。
HOLD_DAYS = {"价值因子": 126, "统一模型": 126, "W3恐惧价值质量": 126}
COST = 0.001            # 单边
MIN_DOLLAR = 2e7
MIN_DEMOTE, T_DEMOTE = 6, -2.6     # 窗口少时临界值要更严
MIN_PROMOTE, T_PROMOTE = 12, 2.2
COLS = ["模型", "日期", "代码", "方向", "窗口", "到期", "比SPY", "比等权"]


def hold_days(model: str) -> int:
    return 126 if str(model).startswith("大师-") else HOLD_DAYS.get(model, DEFAULT_HOLD)


def direction(x) -> int:
    return {"多": 1, "空": -1}.get(str(x), 0)


def dedupe(sig: pd.DataFrame, days: pd.DatetimeIndex, hold: int) -> pd.DataFrame:
    """sig：单个模型的信号。返回加了 d（±1）和 i（入场日下标 = 信号后的下一个交易日）的去重信号。"""
    s = sig.assign(d=sig["方向"].map(direction), 日期=pd.to_datetime(sig["日期"]))
    s = s[s["d"] != 0].sort_values("日期", kind="stable")
    s["i"] = days.searchsorted(pd.DatetimeIndex(s["日期"]), side="right")
    last: dict[str, tuple[int, int]] = {}
    keep = []
    for t, i, d in zip(s["代码"].astype(str), s["i"], s["d"]):
        p = last.get(t)
        ok = p is None or p[1] != d or i - p[0] >= hold
        keep.append(ok)
        if ok:
            last[t] = (i, d)
    return s[np.array(keep, dtype=bool)] if len(s) else s


def fill_exits(o: pd.DataFrame, stale: int = 10) -> pd.DataFrame:
    """离场价：中间缺的沿用上一个价；序列比最新日期早停 ≥stale 个交易日视为退市 / 被收购，按最后价离场，
    不能丢掉（丢掉会漏记退市亏损）。只差几天的是数据没更新，保持缺失，等数据到了再算。"""
    v = o.notna().to_numpy()
    n = len(o)
    last = np.where(v.any(axis=0), n - 1 - v[::-1].argmax(axis=0), -1)
    pending = (np.arange(n)[:, None] > last) & (last > n - 1 - stale)
    return o.ffill().mask(pending)


class Pool:
    """等权股票池：入场前一日的 20 日均成交额达标的股票，同一时间段的平均收益。"""

    def __init__(self, opens: pd.DataFrame, dollar: pd.DataFrame, days: pd.DatetimeIndex, min_names: int = 100):
        self.o = opens.reindex(days)
        self.exit = fill_exits(self.o)
        self.adv = dollar.rolling(20, min_periods=15).mean().reindex(index=days, columns=self.o.columns)
        self.min_names, self.cache = min_names, {}

    def ret(self, i: int, j: int) -> float:
        if (i, j) not in self.cache:
            v = np.nan
            if i > 0:
                liquid = (self.adv.iloc[i - 1] >= MIN_DOLLAR).to_numpy()
                r = (self.exit.iloc[j] / self.o.iloc[i] - 1).to_numpy()[liquid]
                r = r[np.isfinite(r)]
                v = float(r.mean()) if len(r) >= self.min_names else np.nan
            self.cache[i, j] = v
        return self.cache[i, j]


def evaluate(sig: pd.DataFrame, o: pd.DataFrame, pool: Pool) -> pd.DataFrame:
    """每条去重后的信号一行；没到期的按最新开盘价暂算（到期=False，只供参考，不进显著性）。"""
    days, rows, ex = o.index, [], fill_exits(o)
    for model, g in sig.groupby("模型"):
        H = hold_days(model)
        s = dedupe(g, days, H)
        if s.empty:
            continue
        first = int(s["i"].min())
        for r in s.itertuples():
            t, i = str(r.代码), int(r.i)
            done = i + H < len(days)
            j = i + H if done else len(days) - 1
            if t not in o.columns or j <= i:
                continue
            a, b = o[t].iloc[i], ex[t].iloc[j]
            if not (np.isfinite(a) and np.isfinite(b) and a > 0):
                continue
            ret = b / a - 1
            spy = o["SPY"].iloc[j] / o["SPY"].iloc[i] - 1
            net = (lambda bench: r.d * (ret - bench) - 2 * COST)
            idx = t in INDEX
            rows.append([model, r.日期, t, r.d, (i - first) // H, done, net(0 if idx else spy), net(0 if idx else pool.ret(i, j))])
    return pd.DataFrame(rows, columns=COLS)


def summarize(rows: pd.DataFrame) -> dict:
    """单个模型：到期信号数、独立窗口数、两种平均超额、t、自动结论，以及进行中的暂算值。"""
    done, live = rows[rows["到期"].astype(bool)], rows[~rows["到期"].astype(bool)]
    ew = done.dropna(subset=["比等权"])
    w = ew.groupby("窗口")["比等权"].mean()
    t = float(newey_west_t(w, 1)) if len(w) >= 3 and w.std() > 0 else np.nan
    mean = lambda x: float(x.mean()) if x.notna().any() else np.nan  # noqa: E731
    out = {"n": len(done), "windows": len(w), "spy": mean(done["比SPY"]), "ew": mean(done["比等权"]), "t": t,
           "n_live": len(live), "live_ew": mean(live["比等权"])}
    status = "样本不足"
    if len(w) >= MIN_DEMOTE and t <= T_DEMOTE:
        status = "自动降级"
    elif len(w) >= MIN_PROMOTE and t >= T_PROMOTE and out["spy"] > 0:
        status = "待升级"
    elif len(w) >= 3:
        status = "跟踪中"
    return out | {"status": status}
