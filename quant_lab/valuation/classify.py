"""按企业特征选估值方法。规则按顺序匹配，第一条符合的生效；返回（类型, 理由）。"""
from __future__ import annotations

from statistics import median

from . import params as P
from .facts import Facts

# 主方法、参考方法
ROUTES = {
    "数据不足": (None, ()),
    "银行": ("剩余收益模型", ("PB-ROE", "PE", "股息折现 DDM")),
    "REIT": ("P/AFFO", ("P/FFO", "股息折现 DDM", "NAV 资产净值")),
    "发电公用": ("EV/EBITDA", ("DCF", "PE", "Forward PE")),
    "IPO 高成长": ("EV/Sales 情景", ("分部估值 SOTP",)),
    "暂时亏损": ("利润率正常化", ("EV/Sales 情景", "EV/EBITDA")),
    "亏损成长": ("EV/Sales 情景", ("分部估值 SOTP",)),
    "周期": ("利润率正常化", ("EV/EBITDA", "Forward PE")),
    "多元化": ("分部估值 SOTP", ("DCF", "PE", "Forward PE")),
    "薄利转型": ("利润率正常化", ("DCF", "Forward PE")),
    "高成长盈利": ("DCF", ("PEG", "PE", "Forward PE", "FCFE")),
    "稳定盈利": ("DCF", ("PE", "Forward PE", "FCFE", "股息折现 DDM")),
}


def is_cyclical(margins) -> bool:
    m = [x for x in margins if x is not None][-P.CYC_WINDOW:]
    if len(m) < 6 or median(m) <= 0:
        return False
    mid = median(m)
    return any(a >= mid and b < mid * P.CYC_DROP for a, b in zip(m, m[1:]))


def was_profitable(margins) -> bool:
    m = [x for x in margins if x is not None]
    return len(m) >= 5 and median(m[-P.CYC_WINDOW:]) > 0


def classify(f: Facts) -> tuple[str, str]:
    if f.business == "bank":
        return "银行", "银行的负债是原材料，EV、EBITDA 和自由现金流没有意义，要看净资产和 ROE。"
    if f.business == "reit":
        return "REIT", "房地产折旧大但多数不是真实损耗，净利润偏低，要看 AFFO 和股息。"
    if f.business == "power":
        return "发电公用", "重资产、高负债，各家折旧和负债差别大，EV/EBITDA 更可比。"
    if not f.rev or f.ebit is None:
        return "数据不足", "缺少营收或营业利润（或营收为零），没有可靠的估值起点。"
    loss = f.ebit is not None and f.ebit <= 0
    if f.listed_days is not None and f.listed_days < 365 and (loss or (f.q_yoy or 0) > P.HYPER_YOY):
        return "IPO 高成长", "上市不满一年，" + ("过去 12 个月营业亏损，" if loss else "") + "历史太短、增长极快，只能用营收和成熟期利润率做情景。"
    if loss and was_profitable(f.ebit_margins):
        return "暂时亏损", "过去 12 个月营业亏损，但近年多数时候盈利，要看利润率能不能回到正常水平。"
    if loss:
        return "亏损成长", "过去 12 个月营业亏损，PE 和 PEG 没有意义。"
    if is_cyclical(f.ebit_margins):
        return "周期", "近年营业利润率曾从高位跌到中位数的三分之一以下，用当期利润会在景气顶点高估、谷底低估。"
    if len(f.segments) >= 2:
        return "多元化", "各分部的利润率和增长差别很大，合在一起用一个倍数会失真。"
    m = f.ebit / f.rev if f.ebit is not None and f.rev else None
    if m is not None and m < 0.05:
        return "薄利转型", "目前利润率很低，PE 会被放大得没有意义，要看利润率能不能恢复。"
    if (f.rev_yoy or 0) >= 0.20:
        return "高成长盈利", "已经盈利且营收增长超过 20%，要把增长放进现金流和 PEG。"
    return "稳定盈利", "盈利稳定，现金流可以预测。"
