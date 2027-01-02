"""Offline comparison. Time-ordered split. No look-ahead.

Accuracy is reported only when an independent true-direction column is present.
Quote-rule labels on at-quote prints are not accepted as truth for quote-based
algorithms. Without independent labels the report shows agreement and coverage,
and states that those figures are not accuracy.
"""
from __future__ import annotations

from research.dpdc.algorithms import BUY, MID, SELL, SPECIAL, UNKNOWN

ALGORITHMS = ("lee_ready", "tick", "emo", "clnv", "fi", "bjzz", "fusion")
BUCKETS = (
    ("all", 0.0),
    (">=$1M", 1_000_000.0),
    (">=$5M", 5_000_000.0),
    (">=$10M", 10_000_000.0),
)
TRUE_FORBIDDEN_PROXY = "quote_rule"


def time_split(rows: list[dict], *, train_frac: float = 0.7) -> tuple[list[dict], list[dict]]:
    """Earlier prints are in-sample; later prints are out-of-sample. Split is by execution time."""
    ordered = sorted(rows, key=lambda r: (r.get("execution_ns") is None, r.get("execution_ns") or 0))
    if not ordered:
        return [], []
    cut = int(len(ordered) * float(train_frac))
    cut = min(max(cut, 1), len(ordered) - 1) if len(ordered) > 1 else len(ordered)
    return ordered[:cut], ordered[cut:]


def _bucket(rows: list[dict], floor: float) -> list[dict]:
    if floor <= 0:
        return list(rows)
    return [r for r in rows if float(r.get("money") or 0) >= floor]


def _share(part: float, whole: float) -> float | None:
    if whole <= 0:
        return None
    return part / whole


def algorithm_table(rows: list[dict], algo: str, *, true_key: str | None = None) -> dict:
    n = len(rows)
    money = sum(float(r.get("money") or 0) for r in rows)
    labels = [r.get(algo) or UNKNOWN for r in rows]
    directional = [(r, lab) for r, lab in zip(rows, labels) if lab in (BUY, SELL)]
    buy_m = sum(float(r.get("money") or 0) for r, lab in directional if lab == BUY)
    sell_m = sum(float(r.get("money") or 0) for r, lab in directional if lab == SELL)
    classified_m = buy_m + sell_m
    out = {
        "algorithm": algo,
        "n": n,
        "money": money,
        "coverage_n": _share(len(directional), n),
        "coverage_money": _share(classified_m, money),
        "buy_money_share_of_classified": _share(buy_m, classified_m),
        "sell_money_share_of_classified": _share(sell_m, classified_m),
        "bias_buy_minus_sell": None if classified_m <= 0 else (buy_m - sell_m) / classified_m,
        "accuracy_dollar": None,
        "accuracy_note": "not accuracy: no independent true direction labels",
    }
    for lab in (MID, SPECIAL, UNKNOWN):
        sel = [r for r, got in zip(rows, labels) if got == lab]
        out[f"{lab.lower()}_n"] = len(sel)
        out[f"{lab.lower()}_n_share"] = _share(len(sel), n)
        out[f"{lab.lower()}_money_share"] = _share(sum(float(r.get("money") or 0) for r in sel), money)
    if true_key and true_key != TRUE_FORBIDDEN_PROXY:
        scored = []
        for r, lab in zip(rows, labels):
            truth = r.get(true_key)
            if truth in (BUY, SELL) and lab in (BUY, SELL):
                scored.append((r, lab, truth))
        denom = sum(float(r.get("money") or 0) for r, _, _ in scored)
        hit = sum(float(r.get("money") or 0) for r, lab, truth in scored if lab == truth)
        out["accuracy_dollar"] = _share(hit, denom)
        out["accuracy_note"] = "dollar-weighted accuracy vs independent labels " + true_key
        out["accuracy_n"] = len(scored)
    elif true_key == TRUE_FORBIDDEN_PROXY:
        out["accuracy_note"] = (
            "refused: quote-rule labels are circular for quote-based algorithms and are not accuracy"
        )
    return out


def agreement(rows: list[dict], left: str, right: str) -> dict:
    """Share of prints where both algorithms emit BUY or SELL and the sides match. Not accuracy."""
    both = []
    for r in rows:
        a, b = r.get(left), r.get(right)
        if a in (BUY, SELL) and b in (BUY, SELL):
            both.append((r, a == b))
    money = sum(float(r.get("money") or 0) for r, _ in both)
    hit = sum(float(r.get("money") or 0) for r, ok in both if ok)
    return {
        "left": left,
        "right": right,
        "n_both_directional": len(both),
        "agreement_n": _share(sum(1 for _, ok in both if ok), len(both)),
        "agreement_money": _share(hit, money),
        "note": "agreement, not accuracy",
    }


def evaluate(rows: list[dict], *, true_key: str | None = None, train_frac: float = 0.7) -> dict:
    ins, oos = time_split(rows, train_frac=train_frac)
    report = {
        "split": {
            "rule": "time-ordered; first fraction in-sample, remainder out-of-sample",
            "train_frac": train_frac,
            "n_in": len(ins),
            "n_oos": len(oos),
            "oos_start_ns": None if not oos else oos[0].get("execution_ns"),
        },
        "true_labels": bool(true_key and true_key != TRUE_FORBIDDEN_PROXY),
        "buckets": {},
    }
    for name, floor in BUCKETS:
        sample = _bucket(oos, floor)
        report["buckets"][name] = {
            "n": len(sample),
            "algorithms": {algo: algorithm_table(sample, algo, true_key=true_key) for algo in ALGORITHMS},
            "agreement_vs_fusion": {
                algo: agreement(sample, algo, "fusion") for algo in ALGORITHMS if algo != "fusion"
            },
        }
    return report


def _pct(x) -> str:
    if x is None:
        return "n/a"
    return f"{100.0 * float(x):.1f}%"


def _num(x) -> str:
    if x is None:
        return "n/a"
    return f"{float(x):.3f}"


def render_markdown(report: dict, *, title: str, data_note: str, bvc_note: str) -> str:
    lines = [
        f"# {title}",
        "",
        "观察，0 票，PRODUCTION_WEIGHT = 0.0。不构成投资建议。",
        "",
        data_note,
        "",
        "## 样本外切分",
        "",
        f"- 规则：{report['split']['rule']}",
        f"- 样本内笔数：{report['split']['n_in']}；样本外笔数：{report['split']['n_oos']}",
        f"- 独立真实方向标签：{'有' if report['true_labels'] else '无'}",
        "",
        "没有独立真实方向时，下表的 coverage 是给出 BUY 或 SELL 的比例，agreement 是算法之间的一致率。**这些都不是准确率。** 目标准确率 ≥80% 本次无法验证。",
        "",
        "未把“成交价落在买一或卖一、再按报价规则贴上的标签”当作报价类算法的真值，因为那是循环论证。",
        "",
    ]
    for bucket, payload in report["buckets"].items():
        lines += [f"## 样本外 · {bucket}", "", f"笔数：{payload['n']}", ""]
        lines.append("| 算法 | 笔数覆盖 | 金额覆盖 | 金额加权准确率 | 买金额占比 | 买卖偏差 | MID 笔数/金额 | SPECIAL 笔数/金额 | UNKNOWN 笔数/金额 |")
        lines.append("|---|---:|---:|---|---:|---:|---|---|---|")
        for algo, tab in payload["algorithms"].items():
            acc = "不是准确率" if tab["accuracy_dollar"] is None else _pct(tab["accuracy_dollar"])
            lines.append(
                "| {algo} | {cn} | {cm} | {acc} | {buy} | {bias} | {mid} | {sp} | {unk} |".format(
                    algo=algo,
                    cn=_pct(tab["coverage_n"]),
                    cm=_pct(tab["coverage_money"]),
                    acc=acc,
                    buy=_pct(tab["buy_money_share_of_classified"]),
                    bias=_num(tab["bias_buy_minus_sell"]),
                    mid=f"{tab['mid_n']} / {_pct(tab['mid_money_share'])}",
                    sp=f"{tab['special_n']} / {_pct(tab['special_money_share'])}",
                    unk=f"{tab['unknown_n']} / {_pct(tab['unknown_money_share'])}",
                )
            )
        lines += ["", "与 fusion 的一致率（双方都给出 BUY 或 SELL；不是准确率）：", ""]
        lines.append("| 算法 | 双方有方向的笔数 | 笔数一致率 | 金额一致率 |")
        lines.append("|---|---:|---:|---:|")
        for algo, ag in payload["agreement_vs_fusion"].items():
            lines.append(
                f"| {algo} | {ag['n_both_directional']} | {_pct(ag['agreement_n'])} | {_pct(ag['agreement_money'])} |"
            )
        lines.append("")
    lines += ["## BVC 区间买卖金额占比", "", bvc_note, "", "BVC 不给单笔贴 BUY/SELL。", ""]
    return "\n".join(lines)
