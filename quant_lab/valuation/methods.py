"""估值方法库。每个方法返回 Result：三情景每股价值，或“不适用 / 缺数据”及原因。不适用时绝不硬算。"""
from __future__ import annotations

from dataclasses import dataclass, field
from statistics import median

from . import params as P
from .facts import Facts


@dataclass
class Result:
    method: str
    status: str                       # ok / 不适用 / 缺数据
    values: tuple | None = None       # 悲观、基准、乐观，每股
    reason: str = ""
    inputs: dict = field(default_factory=dict)


def na(m, why):
    return Result(m, "不适用", reason=why)


def miss(m, *what):
    return Result(m, "缺数据", reason="缺少：" + "、".join(what))


# ---------- 公共部分 ----------
def cost_of_equity(f: Facts) -> float:
    young = f.listed_days is not None and f.listed_days < 365
    b = P.BETA_DEFAULT if f.beta is None or young else min(max(P.BETA_SHRINK * f.beta + 1 - P.BETA_SHRINK, P.BETA_RANGE[0]), P.BETA_RANGE[1])
    return f.rf + b * P.ERP


def wacc(f: Facts) -> float:
    d = f.debt or 0.0
    return (cost_of_equity(f) * f.mcap + (f.rf + P.CREDIT_SPREAD) * (1 - P.TAX) * d) / (f.mcap + d)


def term_g(f: Facts) -> float:
    """永续增长：不超过 3%，也不超过无风险利率减 1 个百分点（低利率时期不能假设高永续增长），最低 1%。"""
    return min(P.TERMINAL_G, max(f.rf - 0.01, 0.01))


def growth_cap(rev: float) -> float:
    return next(c for lim, c in P.G_CAP if rev < lim)


def start_growth(rev, yoy, cagr, shrink=None) -> float:
    x = [v for v in (yoy, cagr) if v is not None]
    g = (P.G_SHRINK if shrink is None else shrink) * sum(x) / len(x) if x else P.TERMINAL_G
    return min(max(g, P.G_RANGE[0]), P.G_RANGE[1], growth_cap(rev))


def roic(f: Facts) -> float:
    if None in (f.ebit, f.equity, f.debt, f.cash) or f.ebit <= 0:
        return P.ROIC_DEFAULT
    ic = f.equity + f.debt - f.cash
    return P.ROIC_RANGE[1] if ic <= 0 else min(max(f.ebit * (1 - P.TAX) / ic, P.ROIC_RANGE[0]), P.ROIC_RANGE[1])


def fcff_ev(rev0, g0, m0, m1, r, k, gt=P.TERMINAL_G, n=P.YEARS) -> float:
    """两阶段企业价值：增长率从 g0 线性降到 gt，利润率从 m0 线性走到 m1；再投资率 = 增长 ÷ 新增投入回报 k。"""
    if r <= gt:
        raise ValueError("折现率必须大于永续增长率")
    rev, ev = rev0, 0.0
    for t in range(1, n + 1):
        g = g0 + (gt - g0) * (t - 1) / (n - 1)
        rev *= 1 + g
        nopat = rev * (m0 + (m1 - m0) * t / n)
        nopat -= P.TAX * nopat if nopat > 0 else 0.0
        ev += (nopat - max(g, 0) * max(rev * m1 * (1 - P.TAX), 0) / k) / (1 + r) ** t
    last = rev * (1 + gt) * m1 * (1 - P.TAX) * (1 - gt / max(k, r))
    return ev + last / (r - gt) / (1 + r) ** n


def fair_pe(g0, r, roe, gt=P.TERMINAL_G, n=P.YEARS) -> float:
    """1 美元当期利润的合理价格（FCFE 两阶段）：派发率 = 1 − g ÷ ROE。"""
    e, v = 1.0, 0.0
    for t in range(1, n + 1):
        g = g0 + (gt - g0) * (t - 1) / (n - 1)
        e *= 1 + g
        v += e * (1 - min(max(g, 0) / roe, 1)) / (1 + r) ** t
    return v + e * (1 + gt) * (1 - gt / max(roe, r)) / (r - gt) / (1 + r) ** n


def margins(f: Facts) -> tuple:
    """成熟期营业利润率：悲观 = 5 年平均与当前的较低者，乐观 = 较高者，基准 = 两者平均。"""
    now = f.ebit / f.rev
    h = [x for x in f.ebit_margins if x is not None][-5:]
    avg = sum(h) / len(h) if h else now
    return min(now, avg), (now + avg) / 2, max(now, avg)


def gross_margins(f: Facts, k=None) -> tuple:
    return tuple(f.gross / f.rev * x for x in (k or P.GM_TO_EBIT))


def _need(f, *names):
    return [n for n in names if getattr(f, n) is None]


def _ps(f, ev):
    return (ev - f.net_debt) / f.shares


def _corp(f: Facts, method):
    if f.business in ("bank", "reit"):
        return na(method, "银行和 REIT 不用企业价值类方法")
    lack = _need(f, "rev", "ebit", "cash", "debt")
    return miss(method, *lack) if lack else na(method, "营收为零") if f.rev <= 0 else None


# ---------- 方法 ----------
def dcf(f: Facts, dr=0.0, dg=0.0, thin=False) -> Result:
    bad = _corp(f, "DCF")
    if bad:
        return bad
    if f.ebit <= 0:
        return na("DCF", "营业亏损，改用 EV/Sales 情景")
    m = margins(f)
    if thin and f.gross:
        m = tuple(max(a, b) for a, b in zip(m, gross_margins(f, P.GM_THIN)))
    if m[0] <= 0:
        m = (max(m[1], 0.01) / 2, max(m[1], 0.01), max(m[2], 0.01))
    g, r, k = start_growth(f.rev, f.rev_yoy, f.rev_cagr3) + dg, wacc(f) + dr, roic(f)
    v = tuple(_ps(f, fcff_ev(f.rev, g * P.G_MULT[i] if g > 0 else g / P.G_MULT[i], f.ebit / f.rev, m[i], r + P.R_SHIFT[i], k, gt=term_g(f))) for i in range(3))
    return Result("DCF", "ok", v, inputs={"折现率WACC": r, "起始增长": g, "成熟期营业利润率": m, "新增投入回报": k, "永续增长": term_g(f)})


def fcfe(f: Facts) -> Result:
    lack = _need(f, "ni", "equity")
    if lack:
        return miss("FCFE", *lack)
    if f.ni <= 0 or f.equity <= 0:
        return na("FCFE", "净利润或净资产为负")
    roe = min(max(f.ni_used / f.equity, 0.12), 0.35)
    g, r = start_growth(f.rev, f.rev_yoy, f.rev_cagr3), cost_of_equity(f)
    v = tuple(f.eps * fair_pe(g * P.G_MULT[i] if g > 0 else g, r + P.R_SHIFT[i], roe, gt=term_g(f)) for i in range(3))
    return Result("FCFE", "ok", v, inputs={"股权成本": r, "起始增长": g, "ROE（限 12%–35%）": roe})


def pe(f: Facts) -> Result:
    if f.ni is None:
        return miss("PE", "ni")
    if f.ni <= 0:
        return na("PE", "过去 12 个月净利润为负")
    if f.business == "reit":
        return na("PE", "REIT 折旧失真")
    if f.business != "bank" and f.ebit is not None and f.rev and f.ebit / f.rev < 0.05:
        return na("PE", "利润率低于 5%，PE 被放大，没有参考意义")
    roe = min(max(f.ni_used / f.equity, 0.12), 0.35) if f.equity and f.equity > 0 else 0.35
    g, r = start_growth(f.rev, f.rev_yoy, f.rev_cagr3), cost_of_equity(f)
    sh = P.R_SHIFT_STABLE if f.business in ("bank", "power") else P.R_SHIFT
    mult = tuple(fair_pe(g * P.G_MULT[i] if g > 0 else g, r + sh[i], roe, gt=term_g(f)) for i in range(3))
    return Result("PE", "ok", tuple(f.eps * x for x in mult), inputs={"EPS(TTM)": f.eps, "合理PE": mult, "当前PE": f.price / f.eps})


def forward_pe(f: Facts) -> Result:
    if f.eps_fwd is None:
        return miss("Forward PE", "eps_fwd")
    if f.eps_fwd <= 0:
        return na("Forward PE", "预期每股收益为负")
    if f.business == "reit":
        return na("Forward PE", "REIT 折旧失真")
    roe = min(max(f.ni_used / f.equity, 0.12), 0.35) if f.equity and f.equity > 0 and f.ni and f.ni > 0 else 0.15
    g, r = start_growth(f.rev, f.rev_yoy, f.rev_cagr3), cost_of_equity(f)
    if is_peak(f):
        return na("Forward PE", "周期高点的预期利润不能长期外推")
    g = g + (term_g(f) - g) / (P.YEARS - 1)          # 预期利润已包含第一年增长
    mult = tuple(fair_pe(g * P.G_MULT[i] if g > 0 else g, r + P.R_SHIFT[i], roe, gt=term_g(f)) / (1 + r) for i in range(3))
    return Result("Forward PE", "ok", tuple(f.eps_fwd * x for x in mult),
                  inputs={"预期EPS": f.eps_fwd, "来源": f.eps_fwd_source, "合理倍数": mult, "当前倍数": f.price / f.eps_fwd})


def is_peak(f: Facts) -> bool:
    from .classify import is_cyclical
    h = [x for x in f.ebit_margins if x is not None][-P.CYC_WINDOW:]
    return bool(is_cyclical(f.ebit_margins) and f.ebit and f.rev and f.ebit / f.rev > 1.5 * median(h))


def peg(f: Facts) -> Result:
    """PEG 只用每股收益的实际同比（TTM，两期都已公布）。增长低于 8% 或高于 50% 时不适用：前者没有意义，后者不可能长期持续。"""
    if f.ni is None or f.eps_yoy is None:
        return miss("PEG", *_need(f, "ni", "eps_yoy"))
    if f.ni <= 0:
        return na("PEG", "净利润为负")
    if not P.PEG_G[0] <= f.eps_yoy <= P.PEG_G[1]:
        return na("PEG", f"每股收益同比 {f.eps_yoy:.0%}，不在 {P.PEG_G[0]:.0%}–{P.PEG_G[1]:.0%} 之间，PEG 不适用")
    if f.ni_used != f.ni:
        return na("PEG", "净利润含大额非经营收益，每股收益增长不可比")
    if is_peak(f):
        return na("PEG", "周期高点的利润和增长都不可持续")
    v = tuple(f.eps * f.eps_yoy * 100 * x for x in P.PEG)
    return Result("PEG", "ok", v, inputs={"每股收益同比增长": f.eps_yoy, "PEG": P.PEG, "当前PEG": f.price / f.eps / (f.eps_yoy * 100)})


def ev_sales(f: Facts, dr=0.0, dg=0.0) -> Result:
    m = "EV/Sales 情景"
    if f.business in ("bank", "reit"):
        return na(m, "银行和 REIT 不用营收倍数")
    lack = _need(f, "rev", "gross", "ebit", "cash", "debt")
    if lack:
        return miss(m, *lack)
    if f.rev <= 0:
        return na(m, "营收为零")
    hyper = (f.q_yoy or 0) > P.HYPER_YOY and f.rev_run
    base = (f.rev, (f.rev + f.rev_run) / 2, f.rev_run) if hyper else (f.rev,) * 3
    r, m1 = wacc(f) + dr, gross_margins(f)
    gs = tuple(start_growth(b, f.rev_yoy, f.rev_cagr3, P.G_SHRINK_LOSS) + dg for b in base)
    ev = tuple(fcff_ev(base[i], gs[i] * P.G_MULT[i] if gs[i] > 0 else gs[i], f.ebit / f.rev, m1[i], r + P.R_SHIFT[i], P.ROIC_DEFAULT, gt=term_g(f)) for i in range(3))
    return Result(m, "ok", tuple(_ps(f, x) for x in ev), inputs={"折现率WACC": r, "营收基数": base, "起始增长": gs, "成熟期营业利润率": m1,
                  "合理EV/Sales": tuple(e / b for e, b in zip(ev, base)), "当前EV/Sales(TTM)": (f.mcap + f.net_debt) / f.rev})


def ev_ebitda(f: Facts) -> Result:
    m = "EV/EBITDA"
    bad = _corp(f, m)
    if bad:
        return bad
    if f.da is None:
        return miss(m, "da")
    e = f.ebit + f.da
    if e <= 0:
        return na(m, "EBITDA 为负")
    if is_peak(f):
        h = [x for x in f.ebit_margins if x is not None][-P.CYC_WINDOW:]
        e = f.rev * median(h) + f.da
    conv, r, k = max(e - f.da, 0) * (1 - P.TAX) / e, wacc(f), roic(f)
    sh = P.R_SHIFT_STABLE if f.business == "power" else P.R_SHIFT
    g = min(max(start_growth(f.rev, f.rev_yoy, f.rev_cagr3), 0), 0.10)
    mult = tuple(conv * fair_pe(g * P.G_MULT[i], r + sh[i], k, gt=term_g(f)) for i in range(3))
    return Result(m, "ok", tuple(_ps(f, e * x) for x in mult), inputs={"EBITDA": e, "合理倍数": mult, "当前倍数": (f.mcap + f.net_debt) / e, "折现率WACC": r})


def normalized(f: Facts, dr=0.0, dg=0.0) -> Result:
    m = "利润率正常化"
    bad = _corp(f, m)
    if bad:
        return bad
    h = [x for x in f.ebit_margins if x is not None][-10:]
    if len(h) < 6 or len(f.revs) < 4 or min(f.revs) <= 0:
        return na(m, "年度历史不足 6 年，或营收数据异常")
    s = sorted(h)
    q = lambda p: s[int(p * (len(s) - 1))] + (p * (len(s) - 1) % 1) * (s[min(int(p * (len(s) - 1)) + 1, len(s) - 1)] - s[int(p * (len(s) - 1))])  # noqa: E731
    mm = tuple(max(q(p), 0.01) for p in (0.25, 0.5, 0.75))
    avg3 = sum(f.revs[-3:]) / 3
    base = (avg3, (avg3 + f.rev) / 2, f.rev) if f.rev > avg3 else (f.rev, (avg3 + f.rev) / 2, avg3)
    n = len(f.revs) - 1
    g = min(max(0.5 * ((f.revs[-1] / f.revs[0]) ** (1 / n) - 1), 0), 0.08) + dg
    r, k = wacc(f) + dr, max(P.ROIC_DEFAULT, wacc(f))
    v = tuple(_ps(f, fcff_ev(base[i], g * P.G_MULT[i], mm[i], mm[i], r + P.R_SHIFT[i], k, gt=term_g(f))) for i in range(3))
    return Result(m, "ok", v, inputs={"正常化营收": base, "正常化营业利润率（历史 25/50/75 分位）": mm, "当前利润率": f.ebit / f.rev, "起始增长": g, "折现率WACC": r})


def pb_roe(f: Facts, dr=0.0, dg=0.0) -> Result:
    m = "PB-ROE"
    if f.business != "bank":
        return na(m, "主要用于银行和保险")
    lack = _need(f, "ni", "equity")
    if lack:
        return miss(m, *lack)
    if f.ni <= 0:
        return na(m, "ROE 为负")
    r, roe, b = cost_of_equity(f) + dr, f.ni / f.equity, f.equity / f.shares
    gt = term_g(f) + dg
    mult = tuple((roe * P.BANK_ROE[i] - gt) / (r + P.R_SHIFT_STABLE[i] - gt) for i in range(3))
    return Result(m, "ok", tuple(max(x, 0) * b for x in mult), inputs={"每股净资产": b, "ROE": roe, "股权成本": r, "合理PB": mult, "当前PB": f.price / b})


def residual_income(f: Facts, dr=0.0, dg=0.0) -> Result:
    """剩余收益：净资产 + 未来（ROE − 股权成本）× 净资产 的现值。ROE 在 10 年内向股权成本回落一半，之后不再有超额收益的增长。"""
    m = "剩余收益模型"
    if f.business != "bank":
        return na(m, "主要用于银行和保险")
    lack = _need(f, "ni", "equity")
    if lack:
        return miss(m, *lack)
    if f.ni <= 0 or f.equity <= 0:
        return na(m, "ROE 或净资产为负")
    r0, roe0, b0 = cost_of_equity(f) + dr, f.ni / f.equity, f.equity / f.shares
    pay, v = min(max((f.dps or 0) / f.eps, 0.3), 1.0), []        # 回购也减少留存，派发率至少按 30%
    for i in range(3):
        r, roe, b, x = r0 + P.R_SHIFT_STABLE[i], roe0 * P.BANK_ROE[i] + dg, b0, b0
        end = r + P.RI_KEEP * (roe - r)
        for t in range(1, P.YEARS + 1):
            q = roe + (end - roe) * t / P.YEARS
            x += (q - r) * b / (1 + r) ** t
            b *= 1 + max(q, 0) * (1 - pay)
        v.append(max(x + (end - r) * b / r / (1 + r) ** P.YEARS, 0))
    return Result(m, "ok", tuple(v), inputs={"每股净资产": b0, "ROE": roe0, "股权成本": r0, "派息率": pay, "10年后保留的超额ROE比例": P.RI_KEEP, "当前PB": f.price / b0})


def ddm(f: Facts) -> Result:
    m = "股息折现 DDM"
    if not f.dps:
        return na(m, "不分红，或股息太小")
    e = f.affo_ps if f.business == "reit" else f.eps
    if not e or e <= 0:
        return miss(m, "可分配利润")
    if f.dps / e < 0.40:
        return na(m, f"派息率只有 {f.dps / e:.0%}（低于 40%），多数利润通过回购或再投资体现，股息不能代表价值")
    r = cost_of_equity(f)
    g = P.REIT_G if f.business == "reit" else (0.03, 0.04, 0.05)
    v = tuple(f.dps * (1 + g[i]) / (r + P.R_SHIFT_STABLE[i] - g[i]) for i in range(3))
    return Result(m, "ok", v, inputs={"每股股息": f.dps, "增长": g, "股权成本": r, "派息率": f.dps / e})


def _p_ffo(f: Facts, name, ps, dr=0.0, dg=0.0) -> Result:
    if f.business != "reit":
        return na(name, "只用于 REIT")
    if ps is None or not f.dps:
        return miss(name, "每股 AFFO / FFO 或股息")
    r, pay = cost_of_equity(f) + dr, min(f.dps / ps, 1.0)
    mult = tuple(pay * (1 + P.REIT_G[i] + dg) / (r + P.R_SHIFT_STABLE[i] - P.REIT_G[i] - dg) for i in range(3))
    return Result(name, "ok", tuple(ps * x for x in mult), inputs={"每股": ps, "派息率": pay, "合理倍数": mult, "当前倍数": f.price / ps, "股权成本": r, "长期增长": P.REIT_G})


def p_affo(f, dr=0.0, dg=0.0):
    return _p_ffo(f, "P/AFFO", f.affo_ps, dr, dg)


def p_ffo(f):
    return _p_ffo(f, "P/FFO", f.ffo_ps)


def nav(f: Facts) -> Result:
    m = "NAV 资产净值"
    if f.business != "reit":
        return na(m, "只用于 REIT")
    lack = _need(f, "noi", "cash", "debt")
    if lack:
        return miss(m, *lack)
    return Result(m, "ok", tuple(_ps(f, f.noi / c) for c in P.REIT_CAP), inputs={"年化NOI": f.noi, "资本化率": P.REIT_CAP})


def sotp(f: Facts, dr=0.0, dg=0.0) -> Result:
    m = "分部估值 SOTP"
    if len(f.segments) < 2:
        return miss(m, "分部营收和利润")
    if None in (f.cash, f.debt):
        return miss(m, "cash", "debt")
    r, tot, parts = wacc(f) + dr, [0.0] * 3, {}
    for s in f.segments:
        now, g = s["ebit"] / s["rev"], start_growth(s["rev"], s["yoy"], None) + dg
        ev = []
        for i in range(3):
            m1 = max(now, P.SEG_MARGIN[i], 0.0)
            ev.append(fcff_ev(s["rev"], g * P.G_MULT[i] if g > 0 else g, now, m1, r + P.R_SHIFT[i], P.ROIC_DEFAULT if now < 0.10 else 0.25, gt=term_g(f)))
            tot[i] += ev[i]
        parts[s["name"]] = {"年化营收": s["rev"], "当前利润率": now, "起始增长": g, "企业价值": tuple(ev)}
    return Result(m, "ok", tuple(_ps(f, x) for x in tot), inputs={"折现率WACC": r, "分部": parts})


METHODS = {"DCF": dcf, "FCFE": fcfe, "PE": pe, "Forward PE": forward_pe, "PEG": peg, "EV/Sales 情景": ev_sales, "EV/EBITDA": ev_ebitda,
           "利润率正常化": normalized, "PB-ROE": pb_roe, "剩余收益模型": residual_income, "股息折现 DDM": ddm, "P/AFFO": p_affo, "P/FFO": p_ffo, "NAV 资产净值": nav, "分部估值 SOTP": sotp}
SENSITIVE = {"DCF", "EV/Sales 情景", "利润率正常化", "PB-ROE", "剩余收益模型", "P/AFFO", "分部估值 SOTP"}
