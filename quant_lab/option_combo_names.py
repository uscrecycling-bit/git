"""把同一时刻成交的几条腿合成一笔，并写出是什么组合。观察用，0 票。

- 只按结构（到期、行权价、看涨看跌、张数）命名；买卖方向只在每条腿都分得出时才用，分不出就写“方向不明”，不猜。
- 箱式的涨跌抵消，写“不赌涨跌”；两个到期、同一行权价的四条腿涨跌也基本抵消。
- 有的腿金额太小没取到，会写“其他腿没看到”。
"""
from __future__ import annotations

from collections import defaultdict

from quant_lab import option_flow as of

BUY, SELL = 1, -1


def action(right: str, side: str) -> int:
    """推断方向 → 买 1 / 卖 -1 / 不明 0。绿 = 买看涨或卖看跌。"""
    return {"bull": BUY, "bear": SELL}.get(side, 0) * (1 if right == "C" else -1)


def _legs(trades: list[dict]) -> list[dict]:
    """同一合约拆成几笔的先加起来；拆开的方向不一致就当不明。"""
    out: dict[str, dict] = {}
    for t in trades:
        k, act = of.parse(t["symbol"]), 0
        act = action(k["right"], t.get("side", "unk"))
        leg = out.setdefault(t["symbol"], {"right": k["right"], "strike": float(k["strike"]), "exp": str(k["expiration"]), "size": 0, "act": act, "money": 0.0})
        leg["size"] += t["size"]
        leg["money"] += t["money"]
        if leg["act"] != act:
            leg["act"] = 0
    return sorted(out.values(), key=lambda x: (x["exp"], x["strike"], x["right"]))


def _lean(up: bool | None) -> str:
    return "方向不明" if up is None else "偏多" if up else "偏空"


def _two(a: dict, b: dict) -> tuple[str, str]:
    known, same_size = a["act"] * b["act"] != 0, a["size"] == b["size"]
    if a["right"] == b["right"]:
        word = "看涨" if a["right"] == "C" else "看跌"
        if a["exp"] == b["exp"]:
            if known and a["act"] == b["act"]:
                return f"两笔{word}同方向", _lean((a["act"] == BUY) == (a["right"] == "C"))
            up = a["act"] == BUY if known else None  # 买低行权价、卖高行权价 = 偏多，看涨看跌都一样
            return (f"{word}价差" if same_size else f"{word}比例价差"), _lean(up) if same_size else "方向不明"
        return (f"{word}日历价差" if a["strike"] == b["strike"] else f"{word}对角价差或换仓"), "方向不明"
    if a["exp"] != b["exp"]:
        return "看涨加看跌（不同到期）", "方向不明"
    call, put = (a, b) if a["right"] == "C" else (b, a)
    same = a["strike"] == b["strike"]
    if not known:
        return ("同价看涨加看跌（跨式或合成仓）" if same else "看涨加看跌（宽跨式或风险反转）"), "方向不明"
    if call["act"] == put["act"]:
        return ("买" if call["act"] == BUY else "卖") + ("跨式" if same else "宽跨式"), "赌大波动" if call["act"] == BUY else "赌波动小"
    return ("合成仓" if same else "风险反转"), _lean(call["act"] == BUY)


def name(trades: list[dict]) -> dict:
    """trades = 同一时刻的腿：symbol、size、money、side。返回 {name, lean, legs, size, money}。"""
    legs = _legs(trades)
    rights, exps, strikes = [x["right"] for x in legs], sorted({x["exp"] for x in legs}), sorted({x["strike"] for x in legs})
    sizes = [x["size"] for x in legs]
    kind, lean = f"{len(legs)} 腿组合", "方向不明"
    if len(legs) == 1:
        kind = "组合的一腿（其他腿没看到）"
    elif len(legs) == 2:
        kind, lean = _two(*legs)
    elif len(legs) == 3 and len(set(rights)) == 1 and len(exps) == 1 and sizes[0] == sizes[2] and sizes[1] == 2 * sizes[0]:
        kind = ("看涨" if rights[0] == "C" else "看跌") + "蝶式"
        lean = "赌停在中间价附近" if legs[1]["act"] == SELL else "赌离开中间价" if legs[1]["act"] == BUY else "方向不明"
    elif len(legs) == 4 and rights.count("C") == 2:
        if len(exps) == 1 and len(strikes) == 2:
            kind, lean = "箱式（类似借贷）", "不赌涨跌"
        elif len(exps) == 2 and len(strikes) == 1:
            kind, lean = "跨期换仓或日历跨式", "基本不赌涨跌"
        elif len(exps) == 1 and len(set(sizes)) == 1 and len(strikes) in (3, 4):
            kind, lean = ("铁蝶式" if len(strikes) == 3 else "铁鹰式"), "方向不明"
    return {"name": kind, "lean": lean, "legs": legs, "size": max(sizes), "money": sum(x["money"] for x in legs)}


def group(trades: list[dict]) -> list[dict]:
    """trades 另带 ticker、ns、multi。单腿一笔一行，写“买入单腿 Call”“卖出单腿 Put”，分不出买卖就只写“单腿 Call”；组合按同一标的、同一纳秒时间合并。新的在前。"""
    out, combos = [], defaultdict(list)
    for t in trades:
        if t["multi"]:
            combos[t["ticker"], t["ns"]].append(t)
        else:
            got = name([t])
            leg = got["legs"][0]
            word = {BUY: "买入", SELL: "卖出"}.get(leg["act"], "") + "单腿 " + ("Call" if leg["right"] == "C" else "Put")
            out.append({"ticker": t["ticker"], "ns": t["ns"], **got, "name": word, "lean": {"bull": "偏多", "bear": "偏空"}.get(t.get("side"), "方向不明")})
    out += [{"ticker": k[0], "ns": k[1], **name(v)} for k, v in combos.items()]
    return sorted(out, key=lambda r: -r["ns"])
