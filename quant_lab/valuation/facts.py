"""估值输入。金额单位：十亿美元；每股为美元。缺的留 None，不补 0。"""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path

import pandas as pd


@dataclass(frozen=True)
class Facts:
    symbol: str
    name: str
    business: str                 # corp / bank / reit / power
    price: float
    price_as_of: str
    shares: float                 # 十亿股；尽量用完全稀释
    period_end: str               # 最近一期财报截止日
    available_from: str           # 这组财报最早可用的日期（申报日之后）
    rf: float
    currency: str = "USD"
    shares_basis: str = "已发行"
    listed: str | None = None
    beta: float | None = None
    rev: float | None = None      # TTM
    rev_run: float | None = None  # 最新季 ×4
    rev_yoy: float | None = None  # TTM 同比
    q_yoy: float | None = None    # 最新季同比
    rev_cagr3: float | None = None
    gross: float | None = None
    ebit: float | None = None
    da: float | None = None
    ni: float | None = None       # 归属普通股
    cash: float | None = None
    debt: float | None = None
    pref: float = 0.0
    minority: float = 0.0
    equity: float | None = None   # 普通股权益
    ebit_margins: tuple = ()      # 历史年度营业利润率，旧 → 新
    revs: tuple = ()              # 历史年度营收，旧 → 新
    eps_fwd: float | None = None
    eps_fwd_source: str = ""
    dps: float | None = None
    affo_ps: float | None = None
    ffo_ps: float | None = None
    noi: float | None = None
    segments: tuple = ()          # ({name, rev, yoy, ebit}, ...)，最新季年化
    sources: dict = field(default_factory=dict)
    notes: tuple = ()

    @property
    def mcap(self) -> float:
        return self.price * self.shares

    @property
    def net_debt(self) -> float | None:
        return None if self.cash is None or self.debt is None else self.debt - self.cash + self.pref + self.minority

    @property
    def eps(self) -> float | None:
        return None if self.ni is None else self.ni / self.shares

    @property
    def listed_days(self) -> int | None:
        return None if not self.listed else (pd.Timestamp(self.price_as_of) - pd.Timestamp(self.listed)).days

    def check(self) -> None:
        """时点检查：用到的财报必须在价格日当天或之前已经公布。"""
        if pd.Timestamp(self.available_from) > pd.Timestamp(self.price_as_of):
            raise ValueError(f"{self.symbol}: 财报可得日 {self.available_from} 晚于价格日 {self.price_as_of}（未来数据）")
        if pd.Timestamp(self.period_end) >= pd.Timestamp(self.available_from):
            raise ValueError(f"{self.symbol}: 财报截止日不能晚于可得日")
        if self.currency != "USD":
            raise ValueError(f"{self.symbol}: 只支持美元，收到 {self.currency}")
        if not (self.price > 0 and self.shares > 0):
            raise ValueError(f"{self.symbol}: 价格和股数必须为正")

    def to_dict(self) -> dict:
        return asdict(self)


def load(path: str | Path) -> Facts:
    d = json.loads(Path(path).read_text(encoding="utf-8"))
    bad = set(d) - {f.name for f in fields(Facts)}
    if bad:
        raise ValueError(f"不认识的字段：{sorted(bad)}")
    for k in ("ebit_margins", "revs", "segments", "notes"):
        d[k] = tuple(d.get(k, ()))
    return Facts(**d)
