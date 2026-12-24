"""把同一时刻成交的几条腿合成一笔，并写出是什么组合。观察用，0 票。

- 只按结构（到期、行权价、看涨看跌、张数）命名；买卖方向只在每条腿都分得出时才用，分不出就写 Unclear，不猜。
- 价差和蝶式看整张的净价：每条腿都有买卖价时，净价靠近净卖价 = 主动买这个组合，靠近净买价 = 主动卖；在中间仍写 Unclear。
  单条腿成交在中间价时，靠这个常能分出方向。每条腿自己的颜色不改（用户 2026-12-24：图按幸运老师的算法）。
- 箱式的涨跌抵消，写 Neutral；两个到期、同一行权价的四条腿涨跌也基本抵消。
- 有的腿金额太小没取到，会写 others not seen。
"""
from __future__ import annotations

import math
from collections import defaultdict
from datetime import date

from quant_lab import option_flow as of
from quant_lab import option_sides as sides

BUY, SELL = 1, -1
ULTRA = 10_000_000
TILT = 0.15
REPEATS, REPEAT_NS, SPLIT_NS = 3, 30 * 60 * 10**9, 2 * 10**9


def action(right: str, side: str) -> int:
    """推断方向 → 买 1 / 卖 -1 / 不明 0。绿 = 买看涨或卖看跌。"""
    return {"bull": BUY, "bear": SELL}.get(side, 0) * (1 if right == "C" else -1)


def where(right: str, side: str) -> str:
    """成交靠近哪边：主动买 = ASK，主动卖 = BID，中间 = MID，没录到报价 = 空。"""
    return {BUY: "ASK", SELL: "BID"}.get(action(right, side), "MID" if side == "mid" else "")


def _legs(trades: list[dict]) -> list[dict]:
    """同一合约拆成几笔的先加起来；拆开的方向不一致就当不明。"""
    out: dict[str, dict] = {}
    for t in trades:
        k, act = of.parse(t["symbol"]), 0
        act = action(k["right"], t.get("side", "unk"))
        leg = out.setdefault(t["symbol"], {"symbol": t["symbol"], "right": k["right"], "strike": float(k["strike"]), "exp": str(k["expiration"]), "size": 0, "act": act, "at": where(k["right"], t.get("side", "unk")), "money": 0.0, "bid": 0.0, "ask": 0.0})
        bid, ask = t.get("bid"), t.get("ask")
        if leg["bid"] is None or not (bid == bid and ask == ask and bid is not None and ask and 0 <= bid < ask):  # 有一笔没报价，这条腿就不算净价
            leg["bid"] = leg["ask"] = None
        else:
            leg["bid"] += bid * t["size"]
            leg["ask"] += ask * t["size"]
        leg["size"] += t["size"]
        leg["money"] += t["money"]
        if leg["act"] != act:
            leg["act"] = 0
        if leg["at"] != where(k["right"], t.get("side", "unk")):
            leg["at"] = "MIXED"
    for leg in out.values():
        if leg["bid"] is not None:
            leg["bid"], leg["ask"] = leg["bid"] / leg["size"], leg["ask"] / leg["size"]
    return sorted(out.values(), key=lambda x: (x["exp"], x["strike"], x["right"]))


def price(leg: dict) -> float:
    return leg["money"] / leg["size"] / 100


def net_side(legs: list[dict], weights: list[int]) -> int | None:
    """整张组合是主动买（1）、主动卖（-1）还是中间（0）；weights = 买进这个组合时每条腿的正负和倍数。没有报价或报价对不上 → None。"""
    if any(x["bid"] is None for x in legs):
        return None
    pairs = list(zip(legs, weights, strict=True))
    low = sum(w * (x["bid"] if w > 0 else x["ask"]) for x, w in pairs)
    high = sum(w * (x["ask"] if w > 0 else x["bid"]) for x, w in pairs)
    at = (sum(w * price(x) for x, w in pairs) - low) / (high - low)
    if not -sides.OUTSIDE <= at <= 1 + sides.OUTSIDE:
        return None
    return 0 if abs(at - 0.5) < sides.MID else BUY if at > 0.5 else SELL


def spread_line(row: dict) -> str:
    """两条腿的价差：净付 / 净收、保本、最多赚亏（每股和整张）。方向不明只写净价和保本。"""
    if row["name"] not in ("Call Spread", "Put Spread"):
        return ""
    low, high = row["legs"]
    call, width = low["right"] == "C", high["strike"] - low["strike"]
    net = price(low) - price(high) if call else price(high) - price(low)
    if not 0 < net < width:  # 净价不合理：可能不是一张价差，不算
        return ""
    even = f"BE {low['strike'] + net if call else high['strike'] - net:,.2f}"
    if row["lean"] not in ("Bullish", "Bearish"):
        return f"Net ${net:,.2f} (paid or received unclear) | {even}"
    paid = (row["lean"] == "Bullish") == call  # 看涨价差看多、看跌价差看空 = 付钱
    win, lose = (width - net, net) if paid else (net, width - net)
    whole = lambda v: f"${v:,.2f} (${v * row['size'] / 1e4:,.2f}M)"  # noqa: E731
    return f"Net {'debit' if paid else 'credit'} {whole(net)} | {even} | Max profit {whole(win)} | Max loss {whole(lose)}"


def _normal(x: float) -> float:
    return 0.5 * (1 + math.erf(x / 2**0.5))


def delta(leg: dict, spot: float, days: int) -> float:
    """股价涨 1 元，这条腿大约赚多少（买方）。用成交价反推波动率；利率 4%、股息 1% 是近似，只用来看方向。"""
    call, years, strike = leg["right"] == "C", max(days, 0.3) / 365, leg["strike"]
    ahead, paid = spot * math.exp(0.03 * years), price(leg) * math.exp(0.04 * years)
    sign, low, high = 1 if call else -1, 0.01, 4.0
    if paid <= max(sign * (ahead - strike), 0) + 1e-3:  # 几乎没有时间价值
        return float(sign) if sign * (ahead - strike) > 0 else 0.0
    for _ in range(40):
        vol = (low + high) / 2
        width = vol * years**0.5
        d1 = math.log(ahead / strike) / width + width / 2
        worth = sign * (ahead * _normal(sign * d1) - strike * _normal(sign * (d1 - width)))
        low, high = (vol, high) if worth < paid else (low, vol)
    return _normal(d1) - (0 if call else 1)


def tilt(row: dict, spot: float | None, today: date) -> str | None:
    """名称判不出方向、但每条腿都分得出买卖的组合：看股价涨时整张赚还是亏。返回 Bullish / Bearish / Neutral；不能判 → None。

    门槛 15% 是主观定的，未检验。箱式、赌波动的不判。
    """
    legs = row["legs"]
    if row["lean"] != "Unclear" or len(legs) < 2 or not spot or not all(x["act"] for x in legs):
        return None
    parts = [x["act"] * x["size"] * delta(x, spot, (date.fromisoformat(x["exp"]) - today).days) for x in legs]
    gross = sum(map(abs, parts))
    share = sum(parts) / gross if gross else 0.0
    return "Bullish" if share > TILT else "Bearish" if share < -TILT else "Neutral"


def _lean(up: bool | None) -> str:
    return "Unclear" if up is None else "Bullish" if up else "Bearish"


def _two(a: dict, b: dict) -> tuple[str, str]:
    known, same_size = a["act"] * b["act"] != 0, a["size"] == b["size"]
    if a["right"] == b["right"]:
        word = "Call" if a["right"] == "C" else "Put"
        if a["exp"] == b["exp"]:
            if known and a["act"] == b["act"]:
                return f"2x {word} same side", _lean((a["act"] == BUY) == (a["right"] == "C"))
            up = a["act"] == BUY if known else None  # 买低行权价、卖高行权价 = 偏多，看涨看跌都一样
            if same_size and (net := net_side([a, b], [1, -1])) is not None:  # 整张净价比单条腿可靠
                up = None if net == 0 else net == BUY
            return (f"{word} Spread" if same_size else f"{word} Ratio Spread"), _lean(up) if same_size else "Unclear"
        return (f"{word} Calendar" if a["strike"] == b["strike"] else f"{word} Diagonal / Roll"), "Unclear"
    if a["exp"] != b["exp"]:
        return "Call + Put (different expiries)", "Unclear"
    call, put = (a, b) if a["right"] == "C" else (b, a)
    width, paid = put["strike"] - call["strike"], sum(x["money"] / x["size"] / 100 for x in (call, put))
    if width > 0 and same_size and 0.9 * width <= paid <= 1.01 * width:  # 两条深度价内腿加起来约等于行权价差：箱式，便宜的两条腿没看到
        return "Box (financing)", "Neutral"
    same = a["strike"] == b["strike"]
    if not known:
        return ("Straddle or Synthetic" if same else "Strangle or Risk Reversal"), "Unclear"
    if call["act"] == put["act"]:
        return ("Long " if call["act"] == BUY else "Short ") + ("Straddle" if same else "Strangle"), "Long vol" if call["act"] == BUY else "Short vol"
    return ("Synthetic" if same else "Risk Reversal"), _lean(call["act"] == BUY)


def name(trades: list[dict]) -> dict:
    """trades = 同一时刻的腿：symbol、size、money、side。返回 {name, lean, legs, size, money}。"""
    legs = _legs(trades)
    rights, exps, strikes = [x["right"] for x in legs], sorted({x["exp"] for x in legs}), sorted({x["strike"] for x in legs})
    sizes = [x["size"] for x in legs]
    kind, lean = f"{len(legs)}-leg combo", "Unclear"
    if len(legs) == 1:
        kind = "Combo leg (others not seen)"
    elif len(legs) == 2:
        kind, lean = _two(*legs)
    elif len(legs) == 3 and len(set(rights)) == 1 and len(exps) == 1 and sizes[0] == sizes[2] and sizes[1] == 2 * sizes[0]:
        kind = ("Call" if rights[0] == "C" else "Put") + " Butterfly"
        side = net_side(legs, [1, -2, 1])
        side = -legs[1]["act"] if side is None else side
        lean = {BUY: "Pin at middle", SELL: "Away from middle"}.get(side, "Unclear")
    elif len(legs) == 4 and rights.count("C") == 2:
        if len(exps) == 1 and len(strikes) == 2:
            kind, lean = "Box (financing)", "Neutral"
        elif len(exps) == 2 and len(strikes) == 1:
            kind, lean = "Roll / Straddle Calendar", "Neutral"
        elif len(exps) == 1 and len(set(sizes)) == 1 and len(strikes) in (3, 4):
            kind, lean = ("Iron Butterfly" if len(strikes) == 3 else "Iron Condor"), "Unclear"
    return {"name": kind, "lean": lean, "legs": legs, "size": max(sizes), "money": sum(x["money"] for x in legs)}


def how(text: str) -> str:
    """条件码的官方文字说明 → 怎么成交的。带股票的单子方向更难判断，放最前。认不出就返回空，不猜。"""
    t = text.lower()
    out = ["STOCK-TIED"] if "stock" in t else []
    for word, tag in (("compression", "COMPRESSION"), ("floor", "FLOOR"), ("sweep", "SWEEP"), ("cross", "CROSS"), ("auction", "AUCTION")):
        if word in t:
            out.append(tag)
            break
    return " | ".join(out)


def dot(leg: dict) -> str:
    """每条腿自己的颜色：BUY CALL、SELL PUT 绿；SELL CALL、BUY PUT 红；分不出买卖白。"""
    return "⚪" if not leg["act"] else "🟢" if (leg["act"] == BUY) == (leg["right"] == "C") else "🔴"


def detail(legs: list[dict]) -> str:
    """每条腿：BUY 27,500x 01/15/27 140 Call @22.65；分不出买卖就写 ?。"""
    act = {BUY: "BUY", SELL: "SELL"}
    return " + ".join(f"{act.get(x['act'], '?')} {x['size']:,.0f}x {x['exp'][5:7]}/{x['exp'][8:]}/{x['exp'][2:4]} {x['strike']:g} "
                      f"{'Call' if x['right'] == 'C' else 'Put'} @{x['money'] / x['size'] / 100:,.2f}" for x in legs)


def tags(row: dict, spot: float | None, today: date) -> list[str]:
    """一张单的标注。row = group() 的一行；spot = 标的现价，没有就不标价内价外。组合只标方向、期限和大小，不标价内价外。"""
    legs, days = row["legs"], min((date.fromisoformat(x["exp"]) - today).days for x in row["legs"])
    out = [row["lean"].upper(), "0DTE" if days <= 0 else "WEEKLY" if days <= 7 else "SHORT-TERM" if days <= 60 else "MID-TERM" if days <= 365 else "LEAPS"]
    if len(legs) == 1 and spot:
        away = (legs[0]["strike"] / spot - 1) * (1 if legs[0]["right"] == "C" else -1)
        out.append("ATM" if abs(away) <= 0.02 else "DEEP OTM" if away > 0.25 else "OTM" if away > 0 else "ITM")
    if row["money"] >= ULTRA:
        out.append("ULTRA")
    return out


def ticket(row: dict, spot: float | None, today: date, info: dict[str, dict] | None = None) -> str:
    """窗口点开后的完整单子。info[合约] 可带 bid、ask、volume、oi、iv；没有的那一项不写，不猜。OI 是前一个交易日收盘的数。"""
    kind, single = row["name"], row["name"] in ("Call", "Put")
    if single:
        kind = {BUY: "BUY ", SELL: "SELL "}.get(row["legs"][0]["act"], "") + kind.upper()
    lines = [f"{row['ticker']} {kind} ${row['money'] / 1e6:,.2f}M [{' | '.join(tags(row, spot, today) + [row[k] for k in ('how', 'repeat') if row.get(k)])}]",
             " | ".join(([f"Time {row['time']} ET"] if row.get("time") else []) + ([f"Spot {spot:,.2f}"] if spot else []))]
    if line := spread_line(row):
        lines.append(line)
    for x in row["legs"]:
        away = (x["strike"] / spot - 1) * (1 if x["right"] == "C" else -1) if spot else None
        more = ([x["at"]] if x.get("at") else []) + [f"${x['money'] / 1e6:,.2f}M", f"{(date.fromisoformat(x['exp']) - today).days} DTE"] + ([] if away is None else [f"{abs(away):.1%} {'OTM' if away > 0 else 'ITM'}"])
        if single:
            more.append(f"BE {x['strike'] + x['money'] / x['size'] / 100 * (1 if x['right'] == 'C' else -1):,.2f}")
        got = (info or {}).get(x["symbol"], {})
        if got.get("bid") and got.get("ask"):
            more.append(f"Bid {got['bid']:,.2f} / Ask {got['ask']:,.2f}")
        more += [f"{word} {got[k]:,.0f}" for k, word in (("volume", "Day Vol"), ("oi", "Prev OI")) if got.get(k) is not None]
        if got.get("volume") and got.get("oi"):
            more.append(f"Vol/OI {got['volume'] / got['oi']:.1f}x")
        if got.get("iv"):
            more.append(f"IV {got['iv']:.1%}")
        lines += [f"{dot(x)} {detail([x])}", "   " + " | ".join(more)]
    return "\n".join(lines)


def group(trades: list[dict]) -> list[dict]:
    """trades 另带 ticker、ns、multi。单腿一笔一行，只写“Call”或“Put”（用户 2026-12-24），多空看颜色；组合按同一标的、同一纳秒时间合并。新的在前。"""
    out, combos = [], defaultdict(list)
    for t in trades:
        if t["multi"]:
            combos[t["ticker"], t["ns"]].append(t)
        else:
            got = name([t])
            leg = got["legs"][0]
            word = "Call" if leg["right"] == "C" else "Put"
            out.append({"ticker": t["ticker"], "ns": t["ns"], "time": t.get("time"), **got, "name": word, "lean": {"bull": "Bullish", "bear": "Bearish"}.get(t.get("side"), "Unclear")})
    out += [{"ticker": k[0], "ns": k[1], "time": v[0].get("time"), **name(v)} for k, v in combos.items()]
    return sorted(out, key=lambda r: -r["ns"])


def mark_repeats(rows: list[dict]) -> None:
    """同一合约（或同样几条腿）、同一方向，30 分钟内 ≥3 次写 REPEAT；全挤在 2 秒内的多半是一张大单拆开，写 SPLIT。分不出方向的不标。"""
    same = defaultdict(list)
    for r in rows:
        if all(x["act"] for x in r["legs"]):
            same[tuple((x["symbol"], x["act"]) for x in r["legs"])].append(r)
    for hits in same.values():
        hits.sort(key=lambda r: r["ns"])
        for r in hits:
            near = [h["ns"] for h in hits if abs(h["ns"] - r["ns"]) <= REPEAT_NS]
            if len(near) >= REPEATS:
                r["repeat"] = f"{'SPLIT' if max(near) - min(near) <= SPLIT_NS else 'REPEAT'} {len(near)}x"
