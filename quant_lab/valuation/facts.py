"""估值输入。金额单位：十亿美元；每股为美元。缺的留 None，不补 0。"""
from __future__ import annotations

import json
import math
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
    eps_yoy: float | None = None  # 每股收益 TTM 同比（两期都在当时可见，股数同一拆股口径）
    q_yoy: float | None = None    # 最新季同比
    rev_cagr3: float | None = None
    gross: float | None = None
    ebit: float | None = None
    da: float | None = None
    ni: float | None = None       # 归属普通股
    ni_core: float | None = None  # 经营口径净利润（剔除投资收益）；只在比 ni 低 20% 以上时替代 ni
    fcf: float | None = None
    cash: float | None = None     # 含短期投资和长期有价证券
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
        return None if self.ni is None else self.ni_used / self.shares

    @property
    def ni_used(self) -> float | None:
        """PE 类方法用的净利润：大额投资收益不能长期外推。"""
        if self.ni is None or self.ni_core is None or self.business in ("bank", "reit"):
            return self.ni
        return self.ni_core if self.ni > 1.25 * self.ni_core > 0 else self.ni

    @property
    def listed_days(self) -> int | None:
        return None if not self.listed else (pd.Timestamp(self.price_as_of) - pd.Timestamp(self.listed)).days

    def check(self) -> None:
        """数字、时间、合法域检查；不合格直接报错，不带病计算。"""
        for f in fields(self):
            v = getattr(self, f.name)
            for x in v if isinstance(v, tuple) else (v,):
                for z in x.values() if isinstance(x, dict) else (x,):
                    if isinstance(z, bool) or isinstance(z, (int, float)) and not math.isfinite(z):
                        raise ValueError(f"{self.symbol}: {f.name} 不是有限数字：{z}")
        try:
            t = {k: pd.Timestamp(getattr(self, k)) for k in ("price_as_of", "available_from", "period_end")}
        except (ValueError, TypeError) as e:
            raise ValueError(f"{self.symbol}: 日期无法识别（{e}）") from e
        if any(pd.isna(x) for x in t.values()):
            raise ValueError(f"{self.symbol}: 缺少日期")
        if t["available_from"] > t["price_as_of"]:
            raise ValueError(f"{self.symbol}: 财报可得日 {self.available_from} 晚于价格日 {self.price_as_of}（未来数据）")
        if t["period_end"] >= t["available_from"]:
            raise ValueError(f"{self.symbol}: 财报截止日不能晚于可得日")
        if self.currency != "USD":
            raise ValueError(f"{self.symbol}: 只支持美元，收到 {self.currency}")
        if self.business not in ("corp", "bank", "reit", "power"):
            raise ValueError(f"{self.symbol}: 不认识的业务类型 {self.business}")
        if not (self.price > 0 and self.shares > 0):
            raise ValueError(f"{self.symbol}: 价格和股数必须为正")
        if not -0.01 <= self.rf <= 0.20:
            raise ValueError(f"{self.symbol}: 无风险利率 {self.rf} 不在 −1% 到 20% 之间（单位应为小数）")
        for k in ("rev", "gross", "debt", "cash"):
            if (getattr(self, k) or 0) < 0 and k != "gross":
                raise ValueError(f"{self.symbol}: {k} 不能为负")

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
