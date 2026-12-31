"""六大投资机构持仓追踪（Issue #454）：13F 完整快照、逐季变动、共同操作和披露提醒。

归属：SSD 数据中心 / SMC 报告，观察，0 票，不改正式权重。
数据只用 SEC 公开申报。13F 是季度末持仓、约 45 天后公布：不是实时交易，看不到成交价、成交日、空头、
期权行权价 / 到期日 / 合约数 / 权利金。不构成投资建议。

本文件只有纯函数（不联网），方便测试；联网部分在 `quant_lab/institutional_collect.py`。
"""
from __future__ import annotations

import re
from collections import Counter, defaultdict
from datetime import date

# 每家机构一个或多个“申报主体”区间。不同主体之间不可比，绝不跨主体算建仓 / 清仓。
INSTITUTIONS = {
    "duquesne": {"name": "Duquesne", "zh": "德鲁肯米勒", "entities": [{"cik": 1536411}]},
    "appaloosa": {"name": "Appaloosa", "zh": "泰珀", "entities": [{"cik": 1656456}]},
    "coatue": {"name": "Coatue", "zh": "拉丰特", "entities": [{"cik": 1135730}]},
    "pershing": {"name": "Pershing Square", "zh": "阿克曼", "entities": [
        # 旧主体 2026Q2 起改报 13F-NT（持仓由新主体合并申报）；新主体 2026Q1 及以前只报 HHH 一只。
        {"cik": 1336528, "to": "2026-03-31", "label": "旧主体 Pershing Square Capital Management"},
        {"cik": 2026053, "from": "2026-06-30", "label": "现主体 Pershing Square Inc."}]},
    "berkshire": {"name": "Berkshire", "zh": "巴菲特", "entities": [{"cik": 1067983}]},
    # Greenlight 的 13F 由 DME Capital Management 申报；Greenlight Capital Inc（1079114）只监视，不重复相加。
    "greenlight": {"name": "Greenlight", "zh": "艾因霍恩", "entities": [{"cik": 1489933, "label": "申报主体 DME Capital Management"}],
                   "watch": [1079114]},
}
KINDS = {"STOCK": "股票", "ETF": "ETF", "CALL": "Call", "PUT": "Put", "NOTE": "债券", "WARRANT": "权证"}
OPTIONS = ("CALL", "PUT")
ACTIONS = {"NEW": "新建仓", "ADD": "加仓", "CUT": "减仓", "EXIT": "清仓", "REVIEW": "待核"}
OPTION_ACTIONS = {"NEW": "新出现披露", "ADD": "披露增加", "CUT": "披露减少", "EXIT": "退出披露", "REVIEW": "待核"}
MAJOR_PCT = 20.0
SPLITS = [n for n in (2, 3, 4, 5, 6, 7, 8, 10, 12, 15, 20, 25, 30, 40, 50, 100)]
SPLIT_RATIOS = SPLITS + [1 / n for n in SPLITS] + [1.5, 2 / 3]

_ETF = re.compile(r"\bETF\b|\bETN\b|^ISHARES|\bSPDR\b|^VANGUARD .*(FD|FDS|INDEX|TR)\b|^INVESCO (QQQ|EXCH|DB|ACTIV)|^PROSHARES|^DIREXION|^VANECK|"
                  r"^GLOBAL X\b|^ARK ETF|^WISDOMTREE TR|^SELECT SECTOR|^FIRST TR EXCH|^KRANESHARES|^GRAYSCALE", re.I)
_WARRANT = re.compile(r"\*W EXP|\bWARRANT|\bWTS?\b", re.I)
_NOTE = re.compile(r"\bNOTES?\b|\bDEBT\b|\bDBCV\b|\bBOND", re.I)


def kind_of(row: dict) -> str:
    pc = str(row.get("put_call") or "").strip().upper()
    if pc in OPTIONS:
        return pc
    title, issuer = str(row.get("title") or ""), str(row.get("issuer") or "")
    if str(row.get("share_type") or "SH").upper() == "PRN" or _NOTE.search(title):
        return "NOTE"
    if _WARRANT.search(title):
        return "WARRANT"
    return "ETF" if _ETF.search(title) or _ETF.search(issuer) else "STOCK"


def security_key(row: dict) -> str:
    """CUSIP（9 位已含证券类别）+ 类型。类别文字只展示：同一 CUSIP 的写法各季会变，放进键里会造出假的清仓和建仓。"""
    k = kind_of(row)
    return f"{str(row['cusip']).strip().upper()}|{k if k in (*OPTIONS, 'NOTE') else 'EQ'}"


def aggregate(rows: list[dict]) -> dict[str, dict]:
    """同一证券的多行（不同管理人 / 投票权拆分）相加。"""
    out: dict[str, dict] = {}
    for r in rows:
        k = security_key(r)
        h = out.setdefault(k, {"cusip": str(r["cusip"]).strip().upper(), "kind": kind_of(r), "issuer": r["issuer"],
                               "title": r.get("title") or "", "shares": 0.0, "value": 0.0})
        h["shares"] += float(r["shares"])
        h["value"] += float(r["value"])
    return {k: h for k, h in out.items() if h["shares"] > 0}


# ---------------------------------------------------------------- 金额单位

def unit_check(holdings: dict[str, dict], prices: dict[str, float], minimum: int = 3) -> dict:
    """申报市值 ÷ 股数，与季末收盘价比较，判断金额是美元还是千美元。样本不足或不一致时返回未核实，不猜。"""
    ratios = sorted(h["value"] / h["shares"] / prices[h["cusip"]] for k, h in holdings.items()
                    if h["kind"] in ("STOCK", "ETF") and prices.get(h["cusip"]) and h["value"] > 0)
    if len(ratios) < minimum:
        return {"unit": "UNVERIFIED", "scale": None, "samples": len(ratios), "ratio": None}
    med = ratios[len(ratios) // 2]
    for unit, scale in (("USD", 1), ("USD_THOUSANDS", 1000)):
        near = sum(abs(r * scale - 1) < 0.15 for r in ratios)
        if near / len(ratios) >= 0.7:
            return {"unit": unit, "scale": scale, "samples": len(ratios), "ratio": med}
    return {"unit": "UNVERIFIED", "scale": None, "samples": len(ratios), "ratio": med}


# ---------------------------------------------------------------- 更正 / 补充申报

def _order(f: dict) -> tuple:
    return (f.get("accepted") or f["filed"], f["filed"], f["accession"])


def effective_snapshot(filings: list[dict]) -> dict | None:
    """同一主体、同一季度的全部申报 → 有效持仓。RESTATEMENT 整份替换，NEW HOLDINGS 相加；类型不明或解析失败的不采用并写明。"""
    seen, used, notes, rows, base, broken = set(), [], [], None, None, False
    for f in sorted(filings, key=_order):
        if f["accession"] in seen or not f["form"].startswith("13F-HR"):
            continue
        seen.add(f["accession"])
        if f.get("error") or not f.get("rows"):
            notes.append(f"{f['accession']} 解析失败，未采用")
            broken = True
            continue
        kind = str(f.get("amendment") or "").upper()
        if f["form"] == "13F-HR" or kind == "RESTATEMENT":
            if rows is not None:
                notes.append(f"{f['accession']} 整份替换此前申报")
            rows, used = list(f["rows"]), [f]
            base = base or f
        elif kind == "NEW HOLDINGS":
            if rows is None:
                notes.append(f"{f['accession']} 是补充申报，但缺原始申报，未采用")
                broken = True
                continue
            rows, used = rows + list(f["rows"]), used + [f]
            notes.append(f"{f['accession']} 补充 {len(f['rows'])} 行")
        else:
            notes.append(f"{f['accession']} 修订类型不明，未采用")
            broken = True
    if rows is None:
        return None
    complete = all((f.get("entry_total") in (None, len(f["rows"]))) for f in used)
    if not complete:
        notes.append("行数与封面合计不一致")
    return {"rows": rows, "used": used, "notes": notes, "complete": complete and not broken, "first_filed": (base or used[0])["filed"], "last": max(used, key=_order)}


# ---------------------------------------------------------------- 季度比较

def split_factor(prev_px: float, cur_px: float, adj_prev: float | None, adj_cur: float | None) -> float | None:
    """上季股数要乘的倍数。用申报隐含价 ÷ 复权收盘价在两季之间的变化推出；没有复权价返回 None（未核实）。"""
    if not all((prev_px, cur_px, adj_prev, adj_cur)):
        return None
    f = (prev_px / adj_prev) / (cur_px / adj_cur)
    if abs(f - 1) < 0.12:
        return 1.0
    best = min(SPLIT_RATIOS, key=lambda r: abs(f / r - 1))
    return best if abs(f / best - 1) < 0.06 else None


def judge_split(ratio: float, jump: float | None, new_cusip: bool) -> tuple[str, float]:
    """复权价跳变只说明“可能拆股”：分拆上市和特别分红也会跳，但股数不变。要有换 CUSIP 或股数变化佐证才换算。
    ratio = 本季申报股数 ÷ 上季申报股数。返回 (SPLIT / RAW / REVIEW, 倍数)。"""
    if new_cusip or abs(ratio / jump - 1) < 0.1 or jump > 2 and ratio > jump ** 0.5 or jump < 0.5 and ratio < jump ** 0.5:
        return "SPLIT", jump
    if min(1, jump) + 1e-6 < ratio < max(1, jump) - 1e-6 or ratio > jump > 1 or ratio < jump < 1:
        return "REVIEW", 1.0                                  # 拆没拆会改变加减仓方向或幅度，分不清
    return "RAW", 1.0


def looks_like_split(share_ratio: float, px_ratio: float) -> bool:
    """股数和隐含价反向同比例跳变：像拆股或并股，不能当加仓 / 减仓。"""
    return (share_ratio >= 1.8 and px_ratio <= 0.6 or share_ratio <= 0.55 and px_ratio >= 1.7) and abs(share_ratio * px_ratio - 1) < 0.35


def _norm(s: str) -> str:
    return re.sub(r"[^A-Z0-9]", "", re.sub(r"\b(NEW|INC|CORP|CO|LTD|PLC|DEL|THE)\b", "", str(s).upper()))


def link_cusip_changes(prev: dict, cur: dict, tickers: dict[str, str]) -> dict[str, str]:
    """消失的旧 CUSIP ↔ 新出现的 CUSIP：代码相同，或公司名 + 类别都相同，并且两边都唯一。返回 {新键: 旧键}。"""
    def index(keys, src, f):
        g = defaultdict(list)
        for k in keys:
            v = f(src[k])
            if v:
                g[(v, k.split("|")[1])].append(k)
        return {v: ks[0] for v, ks in g.items() if len(ks) == 1}
    gone, new, out = set(prev) - set(cur), set(cur) - set(prev), {}
    for f in (lambda h: tickers.get(h["cusip"]), lambda h: _norm(h["issuer"]) + "/" + _norm(h["title"])):
        a, b = index(gone, prev, f), index(new, cur, f)
        for v in a.keys() & b.keys():
            out[b[v]] = a[v]
            gone.discard(a[v])
            new.discard(b[v])
    return out


def compare(prev: dict | None, cur: dict, tickers: dict[str, str] | None = None,
            adj_prev: dict[str, float] | None = None, adj_cur: dict[str, float] | None = None) -> list[dict]:
    """两份已换算成美元的持仓 → 每只证券的变动。prev 为 None（上一季缺失 / 主体不同）时不得产生任何变动。"""
    if prev is None:
        return []
    tickers, adj_prev, adj_cur = tickers or {}, adj_prev or {}, adj_cur or {}
    linked = link_cusip_changes(prev, cur, tickers)
    used_prev, out = set(linked.values()), []

    def px(h):
        return h["value"] / h["shares"] if h and h["shares"] and h["value"] else None
    for k, h in cur.items():
        pk = k if k in prev else linked.get(k)
        p, note, factor = prev.get(pk) if pk else None, [], 1.0
        if pk and pk != k:
            note.append(f"CUSIP 由 {p['cusip']} 变为 {h['cusip']}")
        base = p["shares"] if p else 0.0
        action = "NEW"
        if p:
            p0, p1 = px(p), px(h)
            f = split_factor(p0, p1, adj_prev.get(p["cusip"]), adj_cur.get(h["cusip"])) if p0 and p1 else None
            ratio, suspect = h["shares"] / p["shares"], False
            if f and f != 1.0:
                verdict, factor = judge_split(ratio, f, pk != k)
                suspect, base = verdict == "REVIEW", base * factor
                note.append(f"拆并股调整 ×{f:g}" if verdict == "SPLIT" else "复权价有跳变，可能是拆股、分拆上市或特别分红；股数按申报原值比较")
            elif f is None and p0 and p1 and looks_like_split(ratio, p1 / p0):
                suspect = True
            diff = h["shares"] - base
            action = "REVIEW" if suspect else "HOLD" if abs(diff) < max(0.5, base * 1e-6) else "ADD" if diff > 0 else "CUT"
            if suspect:
                note.append("像拆并股，没能核实")
        out.append(_change(k, h, p, action, base, h["shares"], factor, note))
    for k, p in prev.items():
        if k not in cur and k not in used_prev:
            out.append(_change(k, p, p, "EXIT", p["shares"], 0.0, 1.0, [], gone=True))
    return out


def _change(key, h, p, action, before, after, factor, note, gone=False) -> dict:
    pct = (after / before - 1) * 100 if before else None
    return {"key": key, "cusip": h["cusip"], "kind": h["kind"], "issuer": h["issuer"], "title": h["title"], "action": action,
            "shares_prev": before, "shares": after, "shares_prev_reported": p["shares"] if p else 0.0, "split_factor": factor,
            "chg_pct": pct, "value_prev": p["value"] if p else 0.0, "value": 0.0 if gone else h["value"],
            "major": action in ("NEW", "EXIT") or (action in ("ADD", "CUT") and pct is not None and abs(pct) >= MAJOR_PCT),
            "note": "；".join(note)}


# ---------------------------------------------------------------- 组装

def quarter_ends(n: int, today: date) -> list[str]:
    out, y, q = [], today.year, (today.month - 1) // 3
    while len(out) < n:
        if q == 0:
            y, q = y - 1, 4
        out.append(f"{y}-{('03-31', '06-30', '09-30', '12-31')[q - 1]}")
        q -= 1
    return out


def previous_quarter(period: str) -> str:
    y, m = int(period[:4]), int(period[5:7])
    return {3: f"{y - 1}-12-31", 6: f"{y}-03-31", 9: f"{y}-06-30", 12: f"{y}-09-30"}[m]


def entity_for(inst: dict, period: str) -> dict | None:
    return next((e for e in inst["entities"] if e.get("from", "") <= period <= e.get("to", "9999")), None)


def build(filings: list[dict], prices: dict[str, dict[str, float]], adjusted: dict[str, dict[str, float]] | None = None,
          tickers: dict[str, str] | None = None, institutions: dict | None = None) -> dict:
    """全部已缓存申报 → 快照 + 变动。prices / adjusted：{季度末: {CUSIP: 原始 / 复权收盘价}}。结果只由输入决定，重跑一致。"""
    adjusted, tickers, institutions = adjusted or {}, tickers or {}, institutions or INSTITUTIONS
    by = defaultdict(list)
    for f in filings:
        by[(int(f["cik"]), f["period"])].append(f)
    snaps, changes, summary = {}, [], {}
    for key, inst in institutions.items():
        for period in sorted({p for (c, p) in by if any(c == e["cik"] for e in inst["entities"])}):
            ent = entity_for(inst, period)
            eff = effective_snapshot(by.get((ent["cik"], period), [])) if ent else None
            if not eff:
                continue
            snaps[(key, period)] = {**eff, "holdings": aggregate(eff["rows"]), "entity": ent}
    _apply_units(snaps, prices)
    for key in institutions:
        periods = sorted(p for (k, p) in snaps if k == key)
        for period in periods:
            s, pq = snaps[(key, period)], previous_quarter(period)
            prev = snaps.get((key, pq))
            state = ("MISSING_PRIOR" if prev is None else "ENTITY_CHANGED" if prev["entity"]["cik"] != s["entity"]["cik"] else
                     "INCOMPLETE" if not (s["complete"] and prev["complete"]) else
                     "UNIT_UNVERIFIED" if not (s["unit"]["scale"] and prev["unit"]["scale"]) else "OK")
            s["compare"] = state
            # 金额单位没核实时，股数变动仍然可靠；只是没有市值，也不能靠隐含价识别拆股 → 不判定，等核实。
            if state == "OK":
                for c in compare(prev["holdings"], s["holdings"], tickers, adjusted.get(pq), adjusted.get(period)):
                    changes.append({"inst": key, "period": period, "ticker": tickers.get(c["cusip"], ""), "filed": s["last"]["filed"],
                                    "accepted": s["last"].get("accepted") or "", "accession": s["last"]["accession"], **c})
        if periods:
            summary[key] = periods[-1]
    return {"snapshots": snaps, "changes": changes, "latest": summary}


def _apply_units(snaps: dict, prices: dict[str, dict[str, float]]) -> None:
    """先用 SEC FTD 季末价核对；样本不够的，再用同季度单位已核实的其他申报的隐含价核对。"""
    ref = {p: dict(v) for p, v in prices.items()}
    for _ in range(2):
        for (_k, period), s in snaps.items():
            if s.get("unit", {}).get("scale"):
                continue
            s["unit"] = unit_check(s["holdings"], ref.get(period, {}))
            if s["unit"]["scale"]:
                for x in s["holdings"].values():
                    x["value"] *= s["unit"]["scale"]
                    if x["kind"] in ("STOCK", "ETF") and x["value"]:
                        ref.setdefault(period, {}).setdefault(x["cusip"], x["value"] / x["shares"])
    for s in snaps.values():
        if not s["unit"]["scale"]:
            for x in s["holdings"].values():
                x["value"] = None


def counts(changes: list[dict], options: bool) -> dict[str, int]:
    c = Counter(x["action"] for x in changes if (x["kind"] in OPTIONS) == options)
    return {a: c.get(a, 0) for a in ACTIONS}


def consensus(changes: list[dict], period: str, blocked: set[tuple[str, str]] = frozenset()) -> list[dict]:
    """blocked：{(机构, 季度)}，当前状态未确认的不参与。同一季度、同一证券、至少两家机构有动作。股票 / ETF、Call、Put 分开统计；有买有卖标为分歧。"""
    g = defaultdict(lambda: {"up": [], "down": []})
    for c in changes:
        if c["period"] == period and (c["inst"], period) not in blocked and c["action"] in ("NEW", "ADD", "CUT", "EXIT") and c["kind"] not in ("NOTE", "WARRANT"):
            group = c["kind"] if c["kind"] in OPTIONS else "EQ"
            e = g[(c["cusip"], group)]
            e.update(issuer=c["issuer"], ticker=c["ticker"], title=c["title"], kind=c["kind"])
            e["up" if c["action"] in ("NEW", "ADD") else "down"].append([c["inst"], c["action"], c["chg_pct"], c["major"]])
    out = [{"cusip": k[0], "group": k[1], **v} for k, v in g.items() if len(v["up"]) + len(v["down"]) >= 2]
    return sorted(out, key=lambda e: (-abs(len(e["up"]) - len(e["down"])), -(len(e["up"]) + len(e["down"])), e["issuer"]))


# ---------------------------------------------------------------- 提醒

def alert_id(c: dict) -> str:
    """按内容去重：整份重述但这只证券没变时，不会因为 accession 不同而重发。"""
    return f"{c['inst']}|{c['period']}|{c['key']}|{c['action']}|{c['shares_prev']:.0f}>{c['shares']:.0f}"


def undelivered(ids: dict[str, str], state: dict) -> list[str]:
    """既不属于首次基线、也没有真正发送过的。只打印过的（previewed）仍算未送达。"""
    return [i for i in ids if i not in state.get("baseline", {}) and i not in state.get("sent", {})]


def _money(v) -> str:
    return "未核实" if v is None else f"{v / 1e8:,.1f} 亿美元" if v >= 1e8 else f"{v / 1e4:,.0f} 万美元"


def alert_text(changes: list[dict], events: list[dict], docs: list[dict], page: str, resumed: bool = False, limit: int = 1900) -> tuple[str, set[str]]:
    """一次检查只出一条中文汇总，返回（文字, 逐条列出的 id）。放不下的写明条数，由看板提供全部明细。"""
    if not (changes or events or docs):
        return "", set()
    head = ["**机构持仓新披露**（季度末持仓，不是实时交易）" if changes or events else "**机构官方资料更新**"]
    if resumed:
        head.append("含提醒暂停期间公布、之前没有发送过的披露。")
    same = defaultdict(lambda: defaultdict(set))
    for c in changes:
        same[(c["period"], c["ticker"] or c["issuer"], c["kind"] if c["kind"] in OPTIONS else "正股")]["买" if c["action"] in ("NEW", "ADD") else "卖"].add(c["inst"])
    multi = [f"{t}{'' if k == '正股' else ' ' + k}（{len(i)} 家同向{d}）" for (_, t, k), ds in same.items() for d, i in ds.items() if len(i) >= 2]
    if multi:
        head.append("⭐ 多机构同向：" + "、".join(multi[:6]))
    body: list[tuple[str, str]] = []                                         # (id, 一行)；id 为空的是小标题
    for e in events:
        body.append((e["id"], f"- 📄 {INSTITUTIONS[e['inst']]['name']} {e['form']}：{e['issuer']}（{e['filed']}；报告义务变化，不等于买卖）<{e['url']}>"))
    for d in docs:
        body.append((d["id"], f"- 📄 PSH 官方{d['kind']}：{d['title']}{'（' + d['date'] + '）' if d['date'] else ''} <{d['url']}>"))
    body = body[:5]
    by = defaultdict(list)
    for c in changes:
        by[(c["inst"], c["period"], c["filed"], c["url"])].append(c)
    for (inst, period, filed, url), cs in by.items():
        body.append(("", f"\n**{INSTITUTIONS[inst]['name']}（{INSTITUTIONS[inst]['zh']}）** 持仓截止 {period}，{filed} 公布 <{url}>"))
        for c in sorted(cs, key=lambda x: -max(x["value"] or 0, x["value_prev"] or 0)):
            opt = c["kind"] in OPTIONS
            act = (OPTION_ACTIONS if opt else ACTIONS)[c["action"]]
            pct = f"（{c['chg_pct']:+.1f}%）" if c["action"] in ("ADD", "CUT") else ""
            val = c["value_prev"] if c["action"] == "EXIT" else c["value"]
            body.append((c["id"], f"- {c['ticker'] or c['issuer'].title()}{' ' + KINDS[c['kind']] if opt else ''} {act}：{c['shares_prev']:,.0f} → {c['shares']:,.0f} {'标的股' if opt else '股'}{pct}，"
                                  f"{'标的市值' if opt else '市值'} {_money(val)}{'（上季末）' if c['action'] == 'EXIT' else ''}"))
    foot = f"\n看板：<{page}>\n不构成投资建议。"
    out, shown = "\n".join(head), set()
    for i, ln in body:
        if len(out) + len(ln) + len(foot) + 60 > limit:
            break
        out += "\n" + ln
        shown |= {i} - {""}
    left = len(changes) + len(events) + len(docs) - len(shown)
    return out + (f"\n……另有 {left} 条没有逐条列出，看板里有全部明细" if left else "") + foot, shown
