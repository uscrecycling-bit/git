"""把输入、分类、方法合成一份估值。主方法给区间，参考方法只作对照，不取平均。"""
from __future__ import annotations

import hashlib
import json
import math
from datetime import datetime, timezone

from . import params as P
from .classify import ROUTES, classify
from .facts import Facts
from .snapshot import to_snapshot
from .methods import METHODS, SENSITIVE, Result, dcf, ev_sales, fcff_ev, growth_cap, term_g, wacc

ALGO = "sqrc.v3.valuation.adaptive"
WHY_NOT = {   # 路由没选到的方法，按类型说明原因
    "银行": "银行用净资产和 ROE", "REIT": "REIT 用 AFFO 和股息", "周期": "当期利润处在周期中，直接外推会失真"}


def _hash(x) -> str:
    return hashlib.sha256(json.dumps(x, sort_keys=True, ensure_ascii=False, default=str).encode()).hexdigest()


def run_method(name: str, f: Facts, kind: str, **kw) -> Result:
    """每个方法独立失败：算不出来或得到非有限数，只影响这一个方法，并写明原因。"""
    try:
        r = dcf(f, thin=True, **kw) if name == "DCF" and kind == "薄利转型" else METHODS[name](f, **kw)
    except (ArithmeticError, TypeError, ValueError, IndexError) as e:
        return Result(name, "不适用", reason=f"计算失败：{type(e).__name__}")
    if r.status == "ok" and not all(isinstance(x, (int, float)) and math.isfinite(x) for x in r.values):
        return Result(name, "不适用", reason="结果不是有限数字")
    return r


def implied_growth(f: Facts) -> float | None:
    """反推：营收从当前（TTM）起要以多高的起始增长率（10 年内线性降到 3%），基准利润率下才值现在的价格。"""
    if f.business in ("bank", "reit") or None in (f.rev, f.ebit, f.cash, f.debt) or f.rev <= 0:
        return None
    if f.ebit <= 0 or f.ebit / f.rev < 0.05:
        r = ev_sales(f)
        m1 = r.inputs["成熟期营业利润率"][1] if r.status == "ok" else None
    else:
        r = dcf(f)
        m1 = r.inputs["成熟期营业利润率"][1] if r.status == "ok" else None
    if not m1 or m1 <= 0:
        return None
    k = max(P.ROIC_DEFAULT, r.inputs.get("新增投入回报", P.ROIC_DEFAULT))
    target, w = f.mcap + f.net_debt, wacc(f)
    lo, hi = -0.2, 1.5
    v = lambda g: fcff_ev(f.rev, g, f.ebit / f.rev, m1, w, k, gt=term_g(f))  # noqa: E731
    if not v(lo) < target < v(hi):
        return None
    for _ in range(60):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if v(mid) < target else (lo, mid)
    return (lo + hi) / 2


def cagr10(g0: float, gt: float = P.TERMINAL_G) -> float:
    x = 1.0
    for t in range(P.YEARS):
        x *= 1 + g0 + (gt - g0) * t / (P.YEARS - 1)
    return x ** (1 / P.YEARS) - 1


def evaluate(f: Facts) -> dict:
    f.check()
    kind, why = classify(f)
    primary, others = ROUTES[kind]
    table = {n: run_method(n, f, kind) for n in METHODS}
    used = primary if primary and table[primary].status == "ok" else next((n for n in others if table[n].status == "ok"), None)
    out = {"类型": kind, "分类理由": why, "主方法": used, "原定主方法": primary, "参考方法": [n for n in others if n != used and table[n].status == "ok"], "方法": {}}
    for n, r in table.items():
        role = "主方法" if n == used else "参考" if n in others and r.status == "ok" else "未采用"
        reason = r.reason or ("" if role != "未采用" else WHY_NOT.get(kind, f"可以计算，但不适合“{kind}”类企业，不作依据"))
        out["方法"][n] = {"状态": r.status, "作用": role, "每股": r.values, "原因": reason, "输入": r.inputs}
    if used is None:
        out |= {"区间": None, "结论": "无法估值", "方向": "unavailable", "可信度": "无", "敏感性": None, "扣分": ["没有任何方法能算"], "安全边际": None}
        return out | {"反推起始增长": None, "反推10年复合增长": None}
    v = tuple(max(x, 0.0) for x in table[used].values)
    v = tuple(sorted(v))
    base = v[1]
    label = "低于悲观价值（可能低估）" if f.price < v[0] else "高于乐观价值（可能高估）" if f.price > v[2] else "在合理区间内，低于基准" if f.price <= base else "在合理区间内，高于基准"
    mos = 1 - f.price / base if base > 0 else None
    sens = None
    if used in SENSITIVE:
        kw = lambda dr, dg: (lambda r: None if r.status != "ok" else round(max(r.values[1], 0), 2))(run_method(used, f, kind, dr=dr, dg=dg))  # noqa: E731
        step = 0.005 if f.business in ("bank", "reit") else 0.01
        gs = 0.005 if f.business in ("bank", "reit") else 0.03
        sens = {"折现率步长": step, "增长步长": gs, "表": [[kw(a * step, b * gs) for b in (-1, 0, 1)] for a in (-1, 0, 1)]}
    bias = P.CLASS_BIAS[kind]
    judge = kind in P.VALIDATED and used == primary        # 只有通过独立验证的类型 + 原定主方法才给方向；其余只给研究区间
    where = "bullish" if f.price < v[0] else "bearish" if f.price > v[2] else "neutral"
    if not judge and where != "neutral":
        label = f"现价{'低于' if where == 'bullish' else '高于'}模型区间，但历史检验没有证明能预测涨跌，不能据此判断{'低估' if where == 'bullish' else '高估'}"
    if not judge:
        where = "unavailable"
    # 可信度：扣分制，规则公开；不是概率
    minus = []
    if bias is None:
        minus.append("这类企业的主方法没有做过历史检验")
    elif kind not in P.UNBIASED:
        minus.append(f"没有通过事先写定的偏差标准（检验段里模型价值约为市价的 {bias:.0%}）")
    elif kind not in P.VALIDATED:
        minus.append("估值没有明显偏差，但历史检验没有证明能预测涨跌")
    if used != primary:
        minus.append(f"原定主方法 {primary} 算不出来")
    if kind in ("IPO 高成长", "亏损成长", "暂时亏损", "薄利转型"):
        minus.append("主要靠远期利润率假设")
    if kind == "周期":
        minus.append("利润处在周期极端位置，正常化结果依赖历史能否重演")
    if f.listed_days is not None and f.listed_days < 365:
        minus.append("上市不满一年")
    if v[0] <= 0 or v[2] / v[0] > 3:
        minus.append("乐观价值超过悲观价值 3 倍")
    peers = [table[n].values[1] for n in out["参考方法"]]
    if peers and any(p > 0 and not 0.5 <= p / base <= 2 for p in peers if base > 0):
        minus.append("参考方法与主方法相差一倍以上")
    if f.notes:
        minus.append(f"有 {len(f.notes)} 项数据说明")
    g = implied_growth(f)
    return out | {"区间": v, "结论": label, "方向": where,
                  "安全边际": mos, "基准相对现价": base / f.price - 1, "可信度": "高" if not minus else "中" if len(minus) <= 2 else "低", "扣分": minus, "敏感性": sens,
                  "反推起始增长": g, "反推10年复合增长": None if g is None else cagr10(g, term_g(f)), "规模增长上限": growth_cap(f.rev) if f.rev else None}


def to_analysis_result(f: Facts, res: dict, generated_at: str | None = None, history: dict | None = None) -> dict:
    """统一合同 sqrc.analysis_result.v1（PR #165 / #168）。未验证：status=observation、vote_weight=0、probability=None。"""
    generated_at = generated_at or datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")
    snap = to_snapshot(f, generated_at)["snapshot_id"]
    miss = sorted({n for n, m in res["方法"].items() if m["状态"] == "缺数据"})
    rng = res["区间"]
    ev = lambda k, v, u: {"name": k, "value": v, "unit": u, "snapshot_id": snap, "source": f.sources.get("财报", ""), "as_of": f.period_end,  # noqa: E731
                          "algorithm_version": P.VERSION, "confirmation_status": "provisional"}
    params = {k: getattr(P, k) for k in dir(P) if k.isupper()}
    return {
        "schema_version": "sqrc.analysis_result.v1", "domain": "valuation", "domain_zh": "智能估值", "instrument_id": f"US.{f.symbol}", "symbol": f.symbol,
        "signal_time": f.price_as_of, "snapshot_ids": [snap], "algorithm_id": ALGO, "algorithm_version": P.VERSION, "parameters_hash": _hash(params)[:16],
        "status": "observation" if rng else "unavailable", "vote_weight": 0.0, "signal_style": "valuation", "direction": res["方向"], "score": None,
        "probability": None, "probability_calibrated": False, "confidence": None,
        "evidence": [ev("fair_value_range", list(rng) if rng else None, "USD/share"), ev("primary_method", res["主方法"], "label"), ev("company_type", res["类型"], "label"),
                     ev("implied_revenue_cagr_10y", res["反推10年复合增长"], "ratio")],
        "valid_until": None, "invalidation": "发布新财报、发生重大融资或并购、10 年期美债变动超过 0.5 个百分点，或股价变动超过 25% 时，需要重新评估",
        "coverage": round(sum(m["状态"] != "缺数据" for m in res["方法"].values()) / len(res["方法"]), 4), "missing_fields": miss,
        "data_quality_status": "partial" if miss or f.notes else "ok",
        "provenance": {"sources": f.sources, "period_end": f.period_end, "available_from": f.available_from, "price_as_of": f.price_as_of, "currency": f.currency, "notes": list(f.notes)},
        "generated_at": generated_at, "valuation": res | ({"历史": history} if history else {})}
