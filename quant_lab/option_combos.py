"""找出没标成组合单的箱式组合。观察用，0 票。

箱式 = 同一到期、两个行权价、看涨看跌四条腿，同一秒成交，低看涨 = 高看跌、高看涨 = 低看跌张数相等。到期拿回的钱固定，等于借贷，和涨跌无关。
2026-12-23 例子：SPX 2027-03-19 7000/8000 各 5,000 张；去掉深度价内的腿以后，只剩看涨 7000，很像“超级看多”。
"""
from __future__ import annotations

from itertools import combinations

import pandas as pd

from quant_lab import option_flow as of

GAP = pd.Timedelta(seconds=1.5)


def mark_boxes(trades: list[dict]) -> int:
    """把箱式的每条腿改成 multi=True，返回改了几笔。trades 要包含小额腿，不能先按金额筛。"""
    groups: dict[tuple, list] = {}
    cluster, last = 0, None
    for at, t in sorted(((pd.Timestamp(t["time"]), t) for t in trades), key=lambda x: x[0]):
        cluster += last is not None and at - last > GAP
        last, k = at, of.parse(t["symbol"])
        groups.setdefault((cluster, k["expiration"]), []).append((k["right"], k["strike"], t))
    changed = 0
    for legs in groups.values():
        size: dict[tuple, float] = {}
        for right, strike, t in legs:
            size[right, strike] = size.get((right, strike), 0) + t["size"]
        both = sorted({s for r, s in size if ("C", s) in size and ("P", s) in size})
        for a, b in combinations(both, 2):
            rich, cheap = size["C", a], size["C", b]
            if size["P", b] != rich or size["P", a] != cheap or min(rich, cheap) < 0.5 * max(rich, cheap):
                continue  # 两条便宜腿有时少几张：零头低于取数门槛或分开报
            for _, strike, t in legs:
                if strike in (a, b) and not t["multi"]:
                    t["multi"] = True
                    changed += 1
    return changed
