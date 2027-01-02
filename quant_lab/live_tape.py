"""盘中大单流水：给电脑窗口用（scripts/live_window.py）。只读行情，不下单。

- 期权成交优先走 OPRA websocket `*`（全市场成交，供 OCIM-01）；报价不能订 `*`，最多 1000 个合约，
  由动态名额分配器订阅（默认 980）。websocket 连不上时退回 REST 轮询。没有新鲜 ws 盘口时，
  最多等 500ms 取 Alpaca latest，然后只写一条记录：bid、ask、quote_lag_ms、quote_source（ws/rest/none）、side。
- 期权：单笔 ≥20 万的都取（组合单的小腿要用），同一时刻的几条腿先用 option_combo_names 合并，再由封存的
  O02 SQRC-OCIM V2.3.1（research/option_combo_v2_3.py，只读调用）做结构识别、方向区间推理、置信度分级与不明原因标注；
  一张单达到分层门槛才显示：个股 ≥25 万，指数 / ETF ≥100 万。
- 方向：活跃期权链先预热成交前买卖价；热门合约每秒再记一次。报价必须 quote_ts <= trade_ts。捕获到的成交前盘口和 OCIM 字段写本机 sidecar，重启和历史回看只读当天已保存的报价，不用今天的快照去填历史成交。未校准分数绝不当真实概率，只给诚实置信度（高/中/低/无法判定）与原因。
- 暗池：场外单笔 ≥100 万（用户 2026-12-24），和私库存档同一门槛；颜色是 Lee-Ready 推断，只作参考。美股 2026-12-06 起 23 小时交易：交易日从前一晚 20:00 到当天 20:00，
  期权没有夜盘，晚上显示上一个交易日的。
"""
from __future__ import annotations

import bisect
import json
import os
import sys
import threading
import time
from collections import OrderedDict, defaultdict, deque
from concurrent.futures import ThreadPoolExecutor
from datetime import date
from io import BytesIO
from pathlib import Path

import pandas as pd

from quant_lab import alpaca_data as ad
from quant_lab import dark_side_resolve as dsr
from quant_lab import darkpool_board as db
from quant_lab import live_flow_view as fv
from quant_lab import live_monitor as lm
from quant_lab import live_nbbo as nbbo
from quant_lab import live_package as pkg
from quant_lab import option_combo_names as cn
from quant_lab import option_flow as of
from quant_lab import option_sides as sides
from quant_lab import sip_sessions as ss
from quant_lab.stream_health import (
    STREAM_OPRA_QUOTES,
    STREAM_OPRA_TRADES,
    STREAM_SIP_EQUITY,
    StreamHealth,
)

try:
    from research import option_combo_v2_1 as ocim_v21
    from research import option_combo_v2_3 as ocim_v23
    HAS_OCIM_V231 = True
except Exception:  # pragma: no cover - minimal deploy fallback
    ocim_v21 = None
    ocim_v23 = None
    HAS_OCIM_V231 = False

try:
    from quant_lab.ocim_v3.live import apply_classification, classify_rows, fallback_fields
    HAS_OCIM_V3 = True
except Exception:  # pragma: no cover - older standalone Windows installs
    apply_classification = None
    classify_rows = None
    fallback_fields = None
    HAS_OCIM_V3 = False

try:
    from quant_lab.ocim_v3.recording import (
        RecordBook,
        build_record,
        default_ocim01_dir,
        is_subthreshold_candidate,
        append_jsonl as append_ocim01_jsonl,
        load_jsonl as load_ocim01_jsonl,
        iter_jsonl as iter_ocim01_jsonl,
        record_key as ocim01_record_key,
        sidecar_path as ocim01_sidecar_path,
        write_jsonl as write_ocim01_jsonl,
    )
    from quant_lab.ocim_v3.constants import PRODUCTION_WEIGHT as OCIM01_WEIGHT
    from quant_lab.ocim_v3.disk_book import DiskOcimBook, is_large_record
    HAS_OCIM01 = OCIM01_WEIGHT == 0.0
except Exception:  # pragma: no cover
    RecordBook = None
    DiskOcimBook = None
    is_large_record = None
    build_record = None
    default_ocim01_dir = None
    is_subthreshold_candidate = None
    append_ocim01_jsonl = None
    load_ocim01_jsonl = None
    iter_ocim01_jsonl = None
    ocim01_record_key = None
    ocim01_sidecar_path = None
    write_ocim01_jsonl = None
    HAS_OCIM01 = False

try:
    from quant_lab.live_flow_view import option_aggressor
except Exception:  # pragma: no cover
    option_aggressor = None

TOP = ["SPY", "QQQ", "IWM", "SMH", "TSLA", "SPCX"]  # 用户 2026-12-23：窗口顶部和“重点”按钮
ULTRA, ULTRA_INDEX = 5_000_000, 10_000_000  # 期权超大单：个股和 ETF / SPX 和 NDX（用户 2026-12-23）
STEP, OVERLAP, WIDE = 3.0, 10, 90  # 每轮间隔；每轮往回多查几秒；每 10 轮多查 90 秒，接住晚到的成交
POLL_TOP = 2000  # 每秒记报价的合约数：今天成交额最大的，和 GitHub 录制同一做法
NIGHT, AFTER = pd.Timedelta(hours=13, minutes=30), pd.Timedelta(hours=4)  # 开盘前 13.5 小时 = 前一晚 20:00；收盘后 4 小时
DARK_BIG = lm.dark_pool_large_order_threshold()
COLORS = 12  # 每秒最多查几笔暗池的报价来上色，新的先查；不挤占实时查询
PRIOR_NS = 3_000_000_000  # 成交前的报价最多用 3 秒内记下的
AFTER_QUOTE_MAX_MS = 1500  # 成交后的报价最多宽容 1.5 秒（与 option_sides 一致）
PRIOR_QUOTE_MAX_MS = 1500  # 成交前因果报价最多 1.5 秒，与 OCIM-01 CAUSAL_OK / option_sides 一致
REST_SNAPSHOT_SOURCE = "snapshot"  # causal REST latest quote; post-trade snapshots stay unused
REST_SNAPSHOT_SOURCE_LEGACY = "rest_snapshot_fallback"
REST_SNAPSHOT_MAX_AGE_S = 120.0  # 覆盖 REST 期权轮询延迟（常见 20–45 秒）；重启回补 / 历史回看 / >120 秒旧成交一律不打 REST
REST_SNAPSHOT_TTL_S = 2.0
REST_SNAPSHOT_TIMEOUT_S = 2.0
REST_SNAPSHOT_BATCH = 100
WORDS = {"看多": "bull", "看空": "bear", "中间": "mid", "偏买": "bull", "偏卖": "bear"}
SIDES = {"Bullish": "bull", "Bearish": "bear", "Pin at middle": "pin", "Short vol": "pin"}  # pin = 赌停在某个价位（用户 2026-12-24：黄色）
NAMES = {"Call Spread": "看涨价差", "Put Spread": "看跌价差", "Call Ratio Spread": "看涨比例价差", "Put Ratio Spread": "看跌比例价差", "Call Calendar": "看涨日历", "Put Calendar": "看跌日历",
         "Call Diagonal / Roll": "看涨对角或移仓", "Put Diagonal / Roll": "看跌对角或移仓", "Call Butterfly": "看涨蝶式", "Put Butterfly": "看跌蝶式", "Iron Condor": "铁鹰", "Iron Butterfly": "铁蝶",
         "Long Straddle": "买跨式", "Short Straddle": "卖跨式", "Long Strangle": "买宽跨", "Short Strangle": "卖宽跨", "Straddle or Synthetic": "跨式或合成", "Strangle or Risk Reversal": "宽跨或风险反转",
         "Risk Reversal": "风险反转", "Synthetic": "合成股票", "Box (financing)": "箱式，借贷用", "Roll / Straddle Calendar": "跨式移仓", "Combo leg (others not seen)": "组合的一腿，其他没看到",
         "Call + Put (different expiries)": "不同到期的 Call 加 Put", "2x Call same side": "两个 Call 同向", "2x Put same side": "两个 Put 同向",
         # O02 SQRC-OCIM V2.3.1 结构名称补充
         "Single Call": "单腿看涨", "Single Put": "单腿看跌", "Vertical Call Spread": "看涨价差", "Vertical Put Spread": "看跌价差",
         "Ratio Call Spread": "看涨比例价差", "Ratio Put Spread": "看跌比例价差", "Calendar Spread": "日历价差", "Calendar Roll": "日历移仓",
         "Diagonal Spread": "对角价差", "Diagonal Roll": "对角移仓", "Ratio Calendar Spread": "比例日历", "Ratio Diagonal Spread": "比例对角",
         "Straddle": "跨式", "Strangle": "宽跨", "Synthetic Stock": "合成股票", "Box Spread": "箱式，借贷用",
         "POTENTIAL_BOX": "残缺箱式", "Orphan Combo Leg": "孤腿组合", "Cross-Expiry C+P": "跨期 Call+Put",
         "Multi-Term Volatility": "跨期波动率", "Call Condor": "看涨鹰式", "Put Condor": "看跌鹰式", "Jelly Roll": "果冻移仓"}
WORDS_OF = {"SPLIT": ("拆单", "一张大单拆成几笔，2 秒内成交，当一笔看"), "REPEAT": ("反复", "30 分钟内同方向出现 3 次以上"), "SWEEP": ("扫单", "同时扫多家交易所，急着成交"),
            "FLOOR": ("场内", "交易大厅里谈好的单"), "CROSS": ("对敲", "买卖双方由同一家撮合，价格多半事先谈好"), "AUCTION": ("竞价", "在交易所短暂竞价后成交"),
            "PACKAGE": ("推断组合", "几个合约同一时刻一起成交，交易所没标多腿，按一张组合看，不逐腿猜方向"),
            "COMPRESSION": ("压缩", "减少持仓用的单，方向意义小"), "STOCK-TIED": ("带股票", "同时买卖股票，多半是对冲，方向不可靠"),
            "0DTE": ("今天到期", ""), "WEEKLY": ("7 天内到期", ""), "SHORT-TERM": ("8–60 天到期", ""), "MID-TERM": ("61–365 天到期", ""), "LEAPS": ("超过一年到期", ""),
            "ATM": ("平价", "行权价离现价 2% 以内"), "ITM": ("价内", "现在就有行权价值"), "OTM": ("价外", "要再走一段才有行权价值"), "DEEP OTM": ("深度价外", "离现价 25% 以上"), "ULTRA": ("超大单", "合计 ≥1000 万美元")}
COND_BADGES = [("SWEEP", "扫单 SWEEP"), ("FLOOR", "场内 FLOOR"), ("CROSS", "对敲 CROSS"), ("AUCTION", "竞价 AUCTION"),
               ("STOCK-TIED", "带股 STOCK-TIED"), ("COMPRESSION", "压缩 COMPRESSION"), ("PACKAGE", "推断组合 PACKAGE")]
# OPRA 单腿成交代码：a b 竞价、c d 对敲、e 场内（多腿代码见 MULTI_LEG_CODES）
OPRA_HOW = {"a": "AUCTION", "b": "AUCTION", "c": "CROSS", "d": "CROSS", "e": "FLOOR", "S": "SWEEP"}
CONF_LABELS = {"HIGH": "高", "MEDIUM": "中", "LOW": "低", "NONE": "无法判定"}
OCIM_DIR_MAP = {
    "BULLISH": ("Bullish", "bull"),
    "BEARISH": ("Bearish", "bear"),
    "PIN_AT_MIDDLE": ("Pin at middle", "pin"),
    "SHORT_VOL": ("Short vol", "pin"),
    "LONG_VOL": ("Long vol", "combo"),
    "AWAY_FROM_MIDDLE": ("Away from middle", "combo"),
    "NEUTRAL": ("Neutral", "combo"),
}
ROOT_OF = {r: t for t in lm.OPTIONS for r in lm.ROOTS.get(t, (t,))}
NO_STOCK = frozenset(lm.INDEX_PROXY)  # 指数没有股票成交，暗池不查 SPX / NDX
_DARK_FETCH_POOL = None
_DARK_FETCH_POOL_LOCK = threading.Lock()


def dark_fetch_pool() -> ThreadPoolExecutor:
    """Live dark-pool poll reuses one pool so worker threads keep their SIP sessions."""
    global _DARK_FETCH_POOL
    with _DARK_FETCH_POOL_LOCK:
        if _DARK_FETCH_POOL is None:
            _DARK_FETCH_POOL = ThreadPoolExecutor(4, thread_name_prefix="dark-fetch")
        return _DARK_FETCH_POOL


def _prev_from_seq(seq, ns: int, price: float) -> tuple[int, float] | None:
    """Scan a time-ordered (ns, price) sequence in place. Do not copy the list."""
    i = bisect.bisect_left(seq, (ns, float("-inf")))
    for j in range(i - 1, -1, -1):
        if seq[j][1] != price:
            return int(seq[j][0]), float(seq[j][1])
    return None


def roots_for(names) -> dict[str, str]:
    """期权根代码 → 标的。SPX 同时收 SPXW。"""
    return {r: t for t in names for r in lm.ROOTS.get(t, (t,))}


# 「异常大单」筛选（用户 2026-12-25；参考 Unusual Whales 的 flow 习惯）：
# 只挑方向清晰、置信度中/高、非场内/对敲、报价新鲜、金额按标的体量达标的期权单，并附上扫单、主动吃单、Vol>OI、短期 OTM 等背景标签。
# 只用已录到的真实字段（成交方式、条件标签、逐腿 Bid/Ask 与成交价、报价延迟、DTE、价内外、Vol/OI），不改变 O02 V2.3.1 的方向或置信度。金额单位是美元。
ACTIONABLE_SIDES = frozenset({"bull", "bear", "pin"})  # 方向清晰：偏多、偏空、赌停位
ACTIONABLE_CONFIDENCE = frozenset({"HIGH", "MEDIUM"})  # 只认中/高置信；低置信和无法判定不算
ACTIONABLE_INDEX = frozenset({"SPX", "NDX", "RUT", "SPXW", "NDXP"})  # 指数期权
ACTIONABLE_ETF = frozenset({"SPY", "QQQ", "IWM", "SMH", "TLT", "GLD", "SLV", "IBIT",
                            "XLF", "XLE", "XLK", "ARKK", "HYG", "EEM"})  # 流动性好的 ETF
ACTIONABLE_MIN_INDEX = lm.OPT_UNUSUAL  # 指数期权金额门槛
ACTIONABLE_MIN_ETF = lm.OPT_UNUSUAL  # 流动性 ETF 金额门槛
ACTIONABLE_MIN_STOCK = lm.OPT_UNUSUAL_STOCK  # 个股异常大单门槛（用户 2026-12-29）
ACTIONABLE_MAX_LAG_MS = 2000  # 报价延迟（绝对值）超过 2 秒视为报价不新鲜
ACTIONABLE_SHORT_OTM_DTE = 45  # 价外且 45 天内到期 → 「短期 OTM」
ACTIONABLE_NEAR_DTE = 30  # 30 天内到期（但不是短期价外）→ 「近月异动」


def actionable_min_money(ticker: str) -> float:
    """「异常大单」金额门槛：指数 / ETF ≥1000 万，个股 ≥100 万。"""
    return float(lm.option_unusual_threshold(ticker))


def _has_quote(leg: dict) -> bool:
    bid, ask = leg.get("bid"), leg.get("ask")
    return bid is not None and ask is not None and bid >= 0 and ask > bid


def _is_floor_or_cross(row: dict, legs: list[dict]) -> bool:
    """场内/对敲：任一腿或整张单的成交方式含 FLOOR/CROSS，或标签里写了「场内」「对敲」。"""
    texts = [str(row.get("how") or ""), str(row.get("tag") or "")]
    texts += [str(x) for x in row.get("cond_tags") or []]
    for leg in legs:
        texts.append(str(leg.get("how") or ""))
        texts += [str(x) for x in leg.get("cond_tags") or []]
    joined = " ".join(texts).upper()
    return "FLOOR" in joined or "CROSS" in joined or "场内" in joined or "对敲" in joined


def _is_sweep(row: dict, legs: list[dict]) -> bool:
    """扫单：成交方式含 SWEEP（官方说明里的 Sweep / Intermarket Sweep 都归到 SWEEP），或条件标签写了扫单。"""
    texts = [str(row.get("how") or ""), str(row.get("tag") or "")] + [str(x) for x in row.get("cond_tags") or []]
    for leg in legs:
        texts.append(str(leg.get("how") or ""))
        texts += [str(x) for x in leg.get("cond_tags") or []]
    joined = " ".join(texts).upper()
    return "SWEEP" in joined or "扫单" in joined


def _is_aggressive(leg: dict) -> bool:
    """主动吃单：这一腿成交在卖价或以上，或在买价或以下（中间价、盘口内都不算）。"""
    if not _has_quote(leg) or leg.get("price") is None:
        return False
    price, bid, ask = float(leg["price"]), float(leg["bid"]), float(leg["ask"])
    return price >= ask - 1e-9 or price <= bid + 1e-9


def _assess_actionable(row: dict) -> tuple[bool, list[str]]:
    """判断一张期权单是否「异常大单」，并给出通过原因和背景的短标签。

    row 是 slim_order 或 card 的结果：需要 ticker、side、confidence、money、multi、legs（逐腿 price/bid/ask、quote_lag_ms、how、cond_tags、dte、moneyness）。
    全部满足才算异常大单：
    1. 方向清晰：side 是 bull / bear / pin；
    2. 置信度中或高（O02 V2.3.1 的 HIGH / MEDIUM）；
    3. 不是场内/对敲单；
    4. 至少一腿有有效 Bid/Ask，且已知的报价延迟绝对值都不超过 2 秒；
    5. 金额达到该标的体量的门槛。
    背景标签（不决定是否通过）：扫单 SWEEP、主动吃单、Vol>OI 疑似开仓、短期 OTM / 近月异动。
    prev_oi 缺失时 Vol>OI 为假，照常判断。
    """
    legs = list(row.get("legs") or [])
    side = row.get("side")
    conf = row.get("confidence") or "NONE"
    if side not in ACTIONABLE_SIDES or conf not in ACTIONABLE_CONFIDENCE:
        return False, []
    if _is_floor_or_cross(row, legs):
        return False, []
    if not any(_has_quote(leg) for leg in legs):
        return False, []
    lags = [leg.get("quote_lag_ms") for leg in legs if leg.get("quote_lag_ms") is not None]
    if any(abs(lag) > ACTIONABLE_MAX_LAG_MS for lag in lags):
        return False, []
    money = float(row.get("money") or 0.0)
    if money < actionable_min_money(str(row.get("ticker") or "")):
        return False, []
    tags = ["高置信" if conf == "HIGH" else "中置信", "电子盘", "金额达标",
            "清晰组合" if row.get("multi") else "单腿主动"]
    if _is_sweep(row, legs):
        tags.append("扫单 SWEEP")
    if any(_is_aggressive(leg) for leg in legs):
        tags.append("主动吃单")
    if row.get("vol_gt_oi") or any(leg.get("vol_gt_oi") for leg in legs):
        tags.append("Vol>OI 疑似开仓")
    dtes = [(leg.get("dte"), str(leg.get("moneyness") or "")) for leg in legs if leg.get("dte") is not None]
    if any(d <= ACTIONABLE_SHORT_OTM_DTE and m in ("OTM", "DEEP OTM") for d, m in dtes):
        tags.append("短期 OTM")
    elif any(d <= ACTIONABLE_NEAR_DTE for d, _ in dtes):
        tags.append("近月异动")
    return True, tags


def top_contracts(orders: list[dict], limit: int = 3) -> list[dict]:
    """一个标的今天金额最大的几张合约（按 到期日 + 行权价 + Call/Put 合并）。

    每条腿按它自己的金额计入所在合约；偏多/偏空按整张单的方向归类（组合单的每条腿跟随整张单的方向）。
    count 是计入这张合约的腿数（≈ 单数）。"""
    groups: dict[tuple, dict] = {}
    for o in orders:
        for leg in o.get("legs") or []:
            exp, right = str(leg.get("exp") or ""), str(leg.get("right") or "")
            strike = float(leg.get("strike") or 0.0)
            g = groups.setdefault((exp, strike, right), {"expiry": exp, "strike": strike, "right": right, "usd": 0.0, "count": 0,
                                                          "bull_usd": 0.0, "bear_usd": 0.0, "last_ns": 0})
            usd = float(leg.get("money") or 0.0)
            g["usd"] += usd
            g["count"] += 1
            if o.get("side") == "bull":
                g["bull_usd"] += usd
            elif o.get("side") == "bear":
                g["bear_usd"] += usd
            g["last_ns"] = max(g["last_ns"], int(o.get("ns") or 0))
    out = sorted(groups.values(), key=lambda g: (-g["usd"], -g["last_ns"], g["expiry"], g["strike"]))[:limit]
    for g in out:
        g.pop("last_ns")
        g["label"] = f"{g['expiry']} {g['strike']:g}{g['right']}".strip()
        g["bias"] = "bull" if g["bull_usd"] > g["bear_usd"] else "bear" if g["bear_usd"] > g["bull_usd"] else ""
        for k in ("usd", "bull_usd", "bear_usd"):
            g[k] = round(g[k], 2)
    return out


def stamp(ns: int) -> str:
    return pd.Timestamp(ns, tz="UTC").tz_convert(ad.NY).strftime("%H:%M:%S.%f")[:-3]


def tape_trade_id(value) -> str:
    if value in (None, ""):
        return ""
    return str(value)


def dark_print_key(symbol, ns, price, size, exchange="", trade_id="") -> tuple:
    """Dark-pool identity: native trade id, else (symbol, exact ns, price, size)."""
    tid = tape_trade_id(trade_id)
    if tid:
        return ("id", str(symbol), tid)
    return dark_print_composite(symbol, ns, price, size)


def dark_print_composite(symbol, ns, price, size) -> tuple:
    """Match key when a copy lacks a trade id: symbol + exact ns + price + size. Not rounded seconds."""
    return (str(symbol), int(ns), float(price), float(size))


def dark_evidence_score(row: dict) -> int:
    """Prefer the copy that already has quote / prev / trade id / classified side."""
    score = 0
    q = row.get("q")
    if isinstance(q, (list, tuple)) and len(q) >= 2 and q[0] and q[1]:
        score += 4
    if row.get("prev") is not None:
        score += 2
    if tape_trade_id(row.get("trade_id")):
        score += 2
    if row.get("side") in ("bull", "bear"):
        score += 1
    if row.get("last_tick_dir") in ("buy", "sell"):
        score += 1
    return score


def merge_dark_row(dst: dict, src: dict) -> dict:
    """Fill missing evidence on dst from src. Never overwrite saved quote/prev with null."""
    if dark_evidence_score(src) > dark_evidence_score(dst):
        richer, poorer = src, dst
        for k, v in richer.items():
            if k == "id":
                continue
            if v is None or v == "" or v == []:
                continue
            dst[k] = v
        src = poorer
    for key in ("q", "prev", "prev_ns", "tick_side", "quote_source", "quote_ts", "quote_age_s",
                "close_ref", "last_tick_dir", "dir_source", "dir_confidence", "trade_id",
                "exchange", "conditions", "at"):
        if dst.get(key) in (None, "", []) and src.get(key) not in (None, "", []):
            dst[key] = src.get(key)
    if dst.get("side") not in ("bull", "bear") and src.get("side") in ("bull", "bear"):
        dst["side"] = src["side"]
    if not tape_trade_id(dst.get("trade_id")) and tape_trade_id(src.get("trade_id")):
        dst["trade_id"] = tape_trade_id(src.get("trade_id"))
    return dst


def is_dark_print(row: dict | None) -> bool:
    """Dark-pool rows have a ticker and no option contract fields."""
    if not row or not row.get("ticker"):
        return False
    if row.get("right") or row.get("strike") is not None:
        return False
    symbol = str(row.get("symbol") or "")
    ticker = str(row.get("ticker") or "")
    return not symbol or symbol == ticker


def dark_rows_match(a: dict, b: dict) -> bool:
    """Same print if trade ids match, or either copy lacks an id and ns+price+size match."""
    if not is_dark_print(a) or not is_dark_print(b):
        return False
    if str(a.get("ticker") or "") != str(b.get("ticker") or ""):
        return False
    try:
        same_print = (int(a.get("ns") or 0) == int(b.get("ns") or 0)
                      and float(a.get("price") or 0) == float(b.get("price") or 0)
                      and float(a.get("size") or 0) == float(b.get("size") or 0))
    except (TypeError, ValueError):
        return False
    if same_print:
        return True
    id_a, id_b = tape_trade_id(a.get("trade_id")), tape_trade_id(b.get("trade_id"))
    return bool(id_a and id_b and id_a == id_b)


def option_print_key(symbol, ns, price, size, exchange="", trade_id="") -> tuple:
    """Option print identity: native trade id, else (symbol, ts, price, size[, exchange])."""
    tid = tape_trade_id(trade_id)
    if tid:
        return ("id", str(symbol), tid)
    exch = str(exchange or "")
    if exch:
        return (str(symbol), int(ns), float(price), float(size), exch)
    return (str(symbol), int(ns), float(price), float(size))


def option_print_base(row: dict | None) -> tuple | None:
    """Exact option print without venue: (symbol, ns, price, size). None for dark-pool rows."""
    if not row or is_dark_print(row) or not row.get("symbol"):
        return None
    try:
        return (str(row["symbol"]), int(row["ns"]), float(row["price"]), float(row["size"]))
    except (KeyError, TypeError, ValueError):
        return None


def merge_option_row(dst: dict, src: dict) -> bool:
    """Fill gaps on the kept option print. Known values are never overwritten."""
    changed = False
    for field in ("exchange", "trade_id", "codes", "how"):
        if not dst.get(field) and src.get(field):
            dst[field] = src[field]
            changed = True
    if dst.get("side") in (None, "", "unk") and src.get("side") not in (None, "", "unk"):
        dst["side"], dst["q"] = src["side"], src.get("q")
        for field in ("quote_source", "quote_lag_ms"):
            if src.get(field) is not None:
                dst[field] = src[field]
        changed = True
    return changed


def dedupe_found(found: list[tuple[tuple, dict]]) -> list[tuple[tuple, dict]]:
    """Keep one row per trade id / composite key. Pagination overlap is not a second print.

    A copy without a trade id matches a fetched copy by symbol + exact ns + price + size.
    """
    seen: set[tuple] = set()
    out: list[tuple[tuple, dict]] = []
    composites: dict[tuple, int] = {}
    for key, row in found:
        ids = [key]
        ticker = str((row or {}).get("ticker") or (row or {}).get("symbol") or "")
        tid = tape_trade_id((row or {}).get("trade_id"))
        if tid:
            ids.append(("id", ticker, tid))
        composite = None
        try:
            if row and row.get("ns") is not None and row.get("price") is not None and row.get("size") is not None:
                composite = dark_print_composite(ticker, row["ns"], row["price"], row["size"])
        except (TypeError, ValueError):
            composite = None
        match_idx = None
        if any(item in seen for item in ids):
            for i, (_, prev) in enumerate(out):
                if dark_rows_match(prev, row or {}):
                    match_idx = i
                    break
        elif composite is not None and composite in composites and is_dark_print(row):
            match_idx = composites[composite]
        if match_idx is not None:
            merge_dark_row(out[match_idx][1], row or {})
            seen.update(ids)
            continue
        seen.update(ids)
        seen.add(key)
        if composite is not None:
            composites[composite] = len(out)
        out.append((key, row))
    return out


def ultra(kind: str, ticker: str, money: float) -> bool:
    return money >= (db.ULTRA if kind == "dark" else ULTRA_INDEX if ticker in lm.INDEX_PROXY else ULTRA)


def quote_pos(price: float, bid: float | None, ask: float | None) -> str:
    """期权成交价相对 Bid/Ask 盘口的位置（中文）。"""
    if bid is None or ask is None or bid <= 0 or ask <= bid:
        return ""
    at = (price - bid) / (ask - bid)
    if at < -0.001:
        return "低于买价"
    if at > 1.001:
        return "高过卖价"
    if at <= 0.40:
        return "靠近买价"
    if at >= 0.60:
        return "靠近卖价"
    return "中间"


def cond_tags_of(how: str, multi: bool) -> list[str]:
    """OPRA 条件标签（中文 + 英文代码）。"""
    tags: list[str] = []
    text = how or ""
    for key, badge in COND_BADGES:
        if key in text:
            tags.append(badge)
    if multi:
        tags.append("跨腿 MLFT")
    if "SPLIT" in text:
        tags.append("拆单 SPLIT")
    return tags


def moneyness_of(right: str, strike: float, spot: float | None) -> str:
    if not spot or spot <= 0:
        return ""
    if abs(strike / spot - 1.0) <= 0.02:
        return "ATM"
    if right == "C":
        return "ITM" if strike < spot else "OTM"
    return "ITM" if strike > spot else "OTM"


def _quote_ns(value) -> int | None:
    if value is None or value == "":
        return None
    if isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value
    if isinstance(value, float):
        return None if value != value else int(value)
    text = str(value).strip()
    if not text:
        return None
    try:
        return int(text)
    except ValueError:
        try:
            return sides.trade_ns(text)
        except Exception:
            return None


def _quote_tuple(q) -> tuple[float | None, float | None, int | None]:
    if not q:
        return None, None, None
    if isinstance(q, dict):
        bid = q.get("bp", q.get("bid"))
        ask = q.get("ap", q.get("ask"))
        q_ns = _quote_ns(q.get("t", q.get("quote_ts_ns", q.get("quote_ns", q.get("q_ns", q.get("quote_ts"))))))
        return bid, ask, q_ns
    bid = q[0] if len(q) > 0 else None
    ask = q[1] if len(q) > 1 else None
    q_ns = _quote_ns(q[2]) if len(q) > 2 else None
    return bid, ask, q_ns


def rest_snapshot_quote_ready(row: dict | None) -> bool:
    """REST snapshot quote is usable only when it is causal and inside the age gate."""
    if not isinstance(row, dict):
        return False
    source = row.get("quote_source")
    if source not in {REST_SNAPSHOT_SOURCE, REST_SNAPSHOT_SOURCE_LEGACY, "snapshot", "massive_rest", "alpaca_latest", "rest_backfill", "rest"}:
        return False
    bid, ask, q_ns = _quote_tuple(row.get("q"))
    trade_ns = row.get("ns", row.get("execution_ts"))
    if bid is None or ask is None or q_ns is None or trade_ns is None:
        return False
    if bid < 0 or ask <= 0:
        return False
    # Quote after the trade never counts, including REST snapshots.
    return nbbo.quote_valid_for_direction(bid, ask, q_ns, trade_ns)


def parse_rest_snapshot(symbol: str, snap: dict | None) -> dict | None:
    """Normalize one OPRA REST snapshot. Missing quote/Greeks stay null; never invents prices."""
    if not symbol or not isinstance(snap, dict):
        return None
    quote = nbbo.parse_latest_quote(snap.get("latestQuote") or snap.get("latest_quote") or {})
    pit = nbbo.parse_snapshot_pit(snap)
    if not quote and pit.get("iv") is None and pit.get("delta") is None:
        return None
    greeks = {
        "delta": pit.get("delta"),
        "gamma": pit.get("gamma"),
        "theta": pit.get("theta"),
        "vega": pit.get("vega"),
        "rho": pit.get("rho"),
    }
    out = {
        "symbol": str(symbol),
        "bid": None if not quote else quote["bid"],
        "ask": None if not quote else quote["ask"],
        "quote_ts": None if not quote else quote["quote_ts"],
        "bid_size": None if not quote else quote.get("bid_size"),
        "ask_size": None if not quote else quote.get("ask_size"),
        "iv": pit.get("iv"),
        "implied_volatility": pit.get("iv"),
        "delta": pit.get("delta"),
        "gamma": pit.get("gamma"),
        "theta": pit.get("theta"),
        "vega": pit.get("vega"),
        "rho": pit.get("rho"),
        "greeks": greeks,
        "underlying_price": pit.get("underlying_price"),
        "greeks_asof": pit.get("greeks_asof"),
        "quote_source": REST_SNAPSHOT_SOURCE,
    }
    return out


def fetch_opra_rest_snapshots(symbols: list[str], timeout: float = REST_SNAPSHOT_TIMEOUT_S, session=None) -> dict:
    """One batched OPRA REST snapshot call. Short timeout; never logs credentials."""
    names = [str(s) for s in symbols or [] if s]
    if not names:
        return {}
    import requests
    from quant_lab.alpaca_rate_budget import acquire

    acquire()
    sess = session or requests
    response = sess.get(
        f"{of.BASE}/snapshots",
        params={"symbols": ",".join(names), "feed": __import__("quant_lab.alpaca_tier", fromlist=["option_feed"]).option_feed()},
        headers=ad._headers(),
        timeout=float(timeout),
    )
    response.raise_for_status()
    payload = response.json() if response is not None else {}
    snaps = (payload or {}).get("snapshots") if isinstance(payload, dict) else None
    return snaps if isinstance(snaps, dict) else {}


class RestSnapshotCache:
    """Thread-safe per-symbol TTL cache so repeat hits share one REST snapshot call."""

    def __init__(self, ttl_s: float = REST_SNAPSHOT_TTL_S, timeout_s: float = REST_SNAPSHOT_TIMEOUT_S, http=None):
        self.ttl_s = float(ttl_s)
        self.timeout_s = float(timeout_s)
        self.http = http
        self._lock = threading.RLock()
        self._cache: dict[str, tuple[float, dict]] = {}
        self.http_calls = 0

    def get_many(self, symbols: list[str]) -> dict[str, dict]:
        names = [str(s) for s in dict.fromkeys(symbols or []) if s]
        if not names:
            return {}
        now = time.monotonic()
        out: dict[str, dict] = {}
        missing: list[str] = []
        with self._lock:
            for symbol in names:
                hit = self._cache.get(symbol)
                if hit and hit[0] > now:
                    out[symbol] = hit[1]
                else:
                    missing.append(symbol)
            if not missing:
                return out
            fetched = self._fetch_locked(missing)
            expire = time.monotonic() + self.ttl_s
            for symbol, snap in fetched.items():
                self._cache[symbol] = (expire, snap)
                out[symbol] = snap
        return out

    def _fetch_locked(self, symbols: list[str]) -> dict[str, dict]:
        parsed: dict[str, dict] = {}
        http = self.http or fetch_opra_rest_snapshots
        for i in range(0, len(symbols), REST_SNAPSHOT_BATCH):
            batch = symbols[i:i + REST_SNAPSHOT_BATCH]
            self.http_calls += 1
            try:
                raw = http(batch, timeout=self.timeout_s)
            except TypeError:
                raw = http(batch)
            except Exception:
                raw = {}
            if not isinstance(raw, dict):
                continue
            snaps = raw.get("snapshots") if isinstance(raw.get("snapshots"), dict) else raw
            if not isinstance(snaps, dict):
                continue
            for symbol in batch:
                snap = snaps.get(symbol)
                got = parse_rest_snapshot(symbol, snap if isinstance(snap, dict) else None)
                if got:
                    parsed[symbol] = got
        return parsed


def _known_neut_order(o: dict | None) -> bool:
    if not isinstance(o, dict):
        return False
    if o.get("side") == "pin":
        return True
    lean = str(o.get("lean") or "")
    if lean in ("Neutral", "Long vol", "Short vol", "Pin at middle", "Away from middle"):
        return True
    text = " ".join(str(o.get(k) or "") for k in ("name", "name_en", "ocim_structure")).upper()
    if o.get("multi") and any(w in text for w in ("STRADDLE", "STRANGLE", "CONDOR", "BUTTERFLY", "CALENDAR", "IRON", "BOX")):
        return True
    how = str(o.get("how") or "").upper()
    return "STOCK-TIED" in how or "STOCK_TIED" in how or bool(o.get("stock_contingent"))


def order_has_valid_quote_evidence(o: dict | None) -> bool:
    """BULL/BEAR requires bid, ask and quote_ts on every displayed leg, 0–1.5s before the trade."""
    if not isinstance(o, dict):
        return False
    legs = o.get("legs") or []
    quotes = o.get("quotes") or {}
    leg_ns = o.get("leg_ns") or {}
    if not legs:
        bid, ask, q_ns = o.get("bid"), o.get("ask"), o.get("quote_ts")
        return nbbo.quote_valid_for_direction(bid, ask, q_ns, o.get("ns"))
    for leg in legs:
        if not isinstance(leg, dict):
            return False
        packed = quotes.get(leg.get("symbol")) if quotes else None
        bid, ask, q_ns = _quote_tuple(packed) if packed else (leg.get("bid"), leg.get("ask"), leg.get("quote_ts"))
        if bid is None:
            bid = leg.get("bid")
        if ask is None:
            ask = leg.get("ask")
        if q_ns is None:
            q_ns = _quote_ns(leg.get("quote_ts", leg.get("quote_ts_ns", leg.get("quote_ns", leg.get("q_ns")))))
        else:
            q_ns = _quote_ns(q_ns)
        if q_ns is None and len(legs) == 1:
            q_ns = _quote_ns(o.get("quote_ts"))
            if bid is None:
                bid = o.get("bid")
            if ask is None:
                ask = o.get("ask")
        trade_ns = _quote_ns(leg.get("ns") or leg_ns.get(leg.get("symbol")) or o.get("ns"))
        if not nbbo.quote_valid_for_direction(bid, ask, q_ns, trade_ns):
            return False
    return True


def enforce_display_quote_direction(o: dict | None) -> dict | None:
    """Display-only: BULL/BEAR without a valid causal quote becomes UNKNOWN / ?. Does not rewrite files."""
    if not isinstance(o, dict):
        return o
    if _known_neut_order(o) and str(o.get("ocim_direction") or "").upper() == "NEUT":
        return o
    if _known_neut_order(o) and o.get("side") in ("pin", "combo") and str(o.get("lean") or "") in (
        "Neutral", "Long vol", "Short vol", "Pin at middle", "Away from middle",
    ):
        return o
    direction = str(o.get("ocim_direction") or "").upper()
    side = o.get("side")
    wants_dir = direction in ("BULL", "BEAR") or side in ("bull", "bear")
    if not wants_dir:
        return o
    if order_has_valid_quote_evidence(o):
        return o
    o["side"] = "unk"
    o["ocim_direction"] = "UNKNOWN"
    o["lean"] = "Unclear"
    o["ocim_tier"] = "U"
    for leg in o.get("legs") or []:
        if isinstance(leg, dict) and not nbbo.quote_valid_for_direction(
            leg.get("bid"), leg.get("ask"), leg.get("quote_ts"), leg.get("ns") or o.get("ns")
        ):
            if leg.get("at") in ("ASK", "BID"):
                leg["at"] = "—"
    return o


def causal_quote_ready(q, trade_ns: int | None, max_age_ms: float | None = None) -> bool:
    bid, ask, q_ns = _quote_tuple(q)
    if bid is None or ask is None or q_ns is None or trade_ns is None or q_ns > int(trade_ns):
        return False
    if max_age_ms is None:
        max_age_ms = sides.MAX_QUOTE_AGE_NS / 1_000_000.0
    age_ms = (int(trade_ns) - int(q_ns)) / 1_000_000.0
    return age_ms <= float(max_age_ms)


def _lag_ms(trade_ns: int | None, quote_ns: int | None) -> int | None:
    """有符号报价延迟（ms）：trade_ns - quote_ns，正数表示报价早于成交（正常）。"""
    if trade_ns is None or quote_ns is None:
        return None
    return int(round((trade_ns - quote_ns) / 1_000_000))


def _explain_reasons(q_flags: list[str], side: str, name: str, ocim_struct: str, regime: str,
                     multi_cand_disagree: bool, has_conflict: bool, is_tilt: bool, is_mid: bool) -> str:
    """为 ❓/⚪ 或置信度受限的单子生成明确、人话原因（绝不瞎猜）。"""
    reasons: list[str] = []
    fset = set(q_flags)
    if "NO_QUOTE" in fset:
        reasons.append("缺盘口报价")
    if "LIKELY_STALE_QUOTE" in fset:
        reasons.append("报价超时")
    if "STOCK_TIED" in fset:
        reasons.append("带股对冲")
    if fset & {"ORPHAN_LEG", "INCOMPLETE", "INCOMPLETE_BOX_LEGS"}:
        reasons.append("孤腿或残缺组合")
    if "LATE" in fset:
        reasons.append("延迟回报")
    if "OUTSIDE_NBBO" in fset:
        reasons.append("成交超出盘口")
    if is_mid or (side == "mid" and "真中间价 MID" not in reasons):
        reasons.append("真中间价 MID")
    if any(k in name or k in ocim_struct for k in ("Roll", "Calendar", "Diagonal")):
        reasons.append("展期/移仓")
    if multi_cand_disagree:
        reasons.append("多候选结构分歧")
    if has_conflict:
        reasons.append("多腿方向冲突")
    if "WIDE_SPREAD" in fset:
        reasons.append("盘口价差过宽")
    if "FLOOR_OR_CROSS" in fset:
        reasons.append("场内/对敲单")
    if "AUCTION" in fset:
        reasons.append("竞价成交")
    if "QUOTE_TS_NA" in fset and "缺盘口报价" not in reasons:
        reasons.append("缺报价时间戳")
    if is_tilt:
        reasons.append("跨期估算")
    if not reasons and side in ("unk", "combo"):
        reasons.append("证据不足" if regime == "AMBIGUOUS_OR_UNOBSERVED" else "方向未定")
    return " · ".join(dict.fromkeys(reasons[:3]))


def classify_ocim_v231(o: dict, trade_date: str | None = None) -> dict:
    """只读调用封存的 O02 SQRC-OCIM V2.3.1 引擎，补齐结构、方向、诚实置信度与原因。"""
    if not HAS_OCIM_V231 or not o:
        conf = "MEDIUM" if o.get("side") in ("bull", "bear", "pin") else "NONE"
        return o | {"ocim_engine": "fallback", "ocim_structure": o.get("name", ""), "confidence": conf,
                    "confidence_label": CONF_LABELS[conf], "reason": "" if conf != "NONE" else "方向未定", "q_flags": []}

    legs_in = o["legs"]
    quotes_map = o.get("quotes") or {}
    leg_ns_map = o.get("leg_ns") or {}
    leg_hows_map = o.get("leg_hows") or {}
    leg_codes_map = o.get("leg_codes") or {}
    is_single = not o.get("multi") and len(legs_in) == 1

    ocim_legs: list[dict] = []
    all_codes: set[str] = set()
    all_hows: set[str] = set()
    all_have_q_ts = True
    any_stale = False
    for x in legs_in:
        sym = x["symbol"]
        bid, ask, q_ns = _quote_tuple(quotes_map.get(sym))
        t_ns = leg_ns_map.get(sym, o.get("ns"))
        lag = _lag_ms(t_ns, q_ns)
        if q_ns is None:
            all_have_q_ts = False
        elif lag is not None and (lag > PRIOR_QUOTE_MAX_MS or lag < -AFTER_QUOTE_MAX_MS):
            any_stale = True
        h_raw = leg_hows_map.get(sym) or o.get("how") or ""
        hows = {tok for tok in h_raw.split(" | ") if tok}
        codes = {c for c in (leg_codes_map.get(sym) or "").split(",") if c}
        all_hows |= hows
        all_codes |= codes
        ocim_legs.append({
            "symbol": sym, "right": x["right"], "strike": float(x["strike"]), "exp": x["exp"],
            "size": int(x["size"]), "price": float(cn.price(x)), "bid": bid, "ask": ask,
            "hows": hows, "codes": codes,
        })

    v1_name = o.get("name", "")
    v1_label = {"bull": "BULLISH", "bear": "BEARISH", "pin": "SHORT_VOL"}.get(o.get("side", "unk"), "UNCLEAR")
    q_flags, q_blocking = ocim_v21.assess_quote_quality(ocim_legs, v1_name, v1_label, is_single)
    if all_have_q_ts:
        q_flags = [f for f in q_flags if f != "QUOTE_TS_NA"]
    if any_stale:
        if "LIKELY_STALE_QUOTE" not in q_flags:
            q_flags = sorted([*q_flags, "LIKELY_STALE_QUOTE"])
        q_blocking = True

    sm = ocim_v21.identify_structure(ocim_legs, v1_name, "STOCK_TIED" in q_flags)
    if not sm.is_complete_structure:
        match_tier = "UNRECOGNIZED"
    elif len(sm.candidates) == 1:
        match_tier = "UNIQUE"
    elif len(sm.candidates) > 1:
        match_tier = "MULTI_CANDIDATE"
    else:
        match_tier = "UNRECOGNIZED"

    dt_str = trade_date or date.today().isoformat()
    tm_str = o.get("time", "10:00:00")
    decomp_res = None
    if len(ocim_legs) >= 3 and match_tier != "UNIQUE":
        try:
            decomp_res = ocim_v23.decompose_complex_combo(ocim_legs, o["ticker"], None, dt_str, tm_str)
        except Exception:
            decomp_res = None

    cand_qty_map = ocim_v23.candidate_signed_qty_map(sm, ocim_legs, match_tier, sm.primary, decomp_res)
    cand_results: dict[str, dict] = {}
    for cname, cqty in cand_qty_map.items():
        cand_results[cname] = ocim_v23.evaluate_candidate_direction_and_exposure(
            legs=ocim_legs, signed_qtys=cqty, sym=o["ticker"], spot=None, dt_str=dt_str, tm=tm_str,
            quote_blocked=q_blocking, q_flags=q_flags, match_tier=match_tier,
            all_codes=all_codes, all_hows=all_hows, cluster_size=1, cluster_mean_at=None,
            iv_change=None, greeks_cache={},
        )

    multi_cand_disagree = False
    if len(cand_results) == 1:
        only = next(iter(cand_results.values()))
        ticket_regime = only["direction_regime"]
        ticket_at = only.get("at")
    elif len(cand_results) > 1:
        vals = list(cand_results.values())
        regimes = [c["direction_regime"] for c in vals]
        ticket_regime = ocim_v23.consensus_candidate_regime(regimes)
        if ticket_regime == "AMBIGUOUS_OR_UNOBSERVED" and len(set(regimes)) > 1:
            multi_cand_disagree = True
        ticket_at = vals[0].get("at")
    else:
        bayes = ocim_v23.compute_bayesian_direction(
            at=None, q_flags=q_flags, match_tier=match_tier,
            all_codes=all_codes, all_hows=all_hows, has_defined_orientation=False,
        )
        ticket_regime = bayes.direction_regime
        ticket_at = None

    is_mid = (not q_blocking) and (ticket_at is not None) and (0.40 <= float(ticket_at) <= 0.60) and (ticket_regime == "AMBIGUOUS_OR_UNOBSERVED")
    leg_acts = [x.get("act", 0) for x in legs_in]
    has_conflict = len(legs_in) > 1 and all(a == 0 for a in leg_acts) and ticket_regime == "AMBIGUOUS_OR_UNOBSERVED" and not is_mid and "NO_QUOTE" not in q_flags

    side = o.get("side", "unk")
    lean = o.get("lean", "Unclear")
    name = o.get("name", "")
    ocim_acts: list[int] | None = None

    if name in ("", "Combo", "Multi-leg") or (sm.primary in ("POTENTIAL_BOX", "Orphan Combo Leg")):
        name = sm.primary

    if not q_blocking and ticket_regime in ("INTERVAL_BUY", "SCORE_LEAN_BUY", "INTERVAL_SELL", "SCORE_LEAN_SELL"):
        is_fwd = ticket_regime in ("INTERVAL_BUY", "SCORE_LEAN_BUY")
        if is_single:
            ocim_acts = [1] if is_fwd else [-1]
            call = legs_in[0]["right"] == "C"
            side = ("bull" if call else "bear") if is_fwd else ("bear" if call else "bull")
            lean = "Bullish" if side == "bull" else "Bearish"
        elif sm.direction_map and sm.ref_signed_qtys and len(sm.ref_signed_qtys) == len(legs_in):
            dir_key = sm.direction_map[0] if is_fwd else sm.direction_map[1]
            if dir_key in OCIM_DIR_MAP:
                lean, side = OCIM_DIR_MAP[dir_key]
            ocim_acts = [(1 if q > 0 else -1) if is_fwd else (-1 if q > 0 else 1) for q in sm.ref_signed_qtys]
    elif is_mid:
        if is_single:
            side, lean = "mid", "Unclear"
        elif side not in ("bull", "bear", "pin"):
            side, lean = "mid", "Unclear"
    elif q_blocking:
        if any(f in q_flags for f in ("STOCK_TIED", "LIKELY_STALE_QUOTE", "ORPHAN_LEG", "INCOMPLETE", "LATE")):
            side = "combo" if o.get("multi") else "unk"
            lean = "Unclear"

    is_tilt = bool(o.get("tilt"))
    fset = set(q_flags)
    if side in ("unk", "mid", "combo") or (q_blocking and "NO_QUOTE" not in fset):
        conf = "NONE"
    elif "NO_QUOTE" in fset:
        conf = "LOW" if side in ("bull", "bear", "pin") else "NONE"
    elif is_tilt:
        conf = "LOW"
    elif (ticket_regime in ("INTERVAL_BUY", "INTERVAL_SELL")
          and match_tier == "UNIQUE"
          and not (fset & {"QUOTE_TS_NA", "LIKELY_STALE_QUOTE", "WIDE_SPREAD", "STOCK_TIED", "FLOOR_OR_CROSS", "AUCTION", "OUTSIDE_NBBO"})):
        conf = "HIGH"
    elif ticket_regime in ("INTERVAL_BUY", "INTERVAL_SELL", "SCORE_LEAN_BUY", "SCORE_LEAN_SELL"):
        conf = "LOW" if ("FLOOR_OR_CROSS" in fset and "WIDE_SPREAD" in fset) else "MEDIUM"
    elif side in ("bull", "bear", "pin"):
        conf = "MEDIUM" if not (fset & {"QUOTE_TS_NA", "WIDE_SPREAD"}) else "LOW"
    else:
        conf = "NONE"

    reason = ""
    if conf != "HIGH" or side in ("unk", "mid", "combo"):
        reason = _explain_reasons(q_flags, side, name, sm.primary, ticket_regime, multi_cand_disagree, has_conflict, is_tilt, is_mid)

    return o | {
        "name": name,
        "lean": lean,
        "side": side,
        "ocim_engine": f"O02-{ocim_v23.VERSION}",
        "ocim_structure": sm.primary,
        "ocim_regime": ticket_regime,
        "ocim_acts": ocim_acts,
        "confidence": conf,
        "confidence_label": CONF_LABELS[conf],
        "reason": reason,
        "q_flags": q_flags,
    }


def make_order(legs: list[dict], trade_date: str | None = None) -> dict | None:
    """同一张单的几笔成交 → 一张单；不够大就返回 None。单腿看它自己；组合看合计，并且不能每条腿都是深度价内。"""
    classify_legs = list(legs)
    legs = [x for x in legs if not x.get("_companion")] or classify_legs
    first, floor = legs[0], lm.option_large_order_threshold(legs[0]["ticker"])
    if all(x["deep"] for x in legs) or sum(x["money"] for x in legs) < floor:
        return None
    quotes = {}
    leg_quote_sources, leg_iv, leg_greeks, leg_quote_lag_ms = {}, {}, {}, {}
    for x in classify_legs:
        bid, ask, q_ns = _quote_tuple(x.get("q"))
        if (bid is None or ask is None or q_ns is None) and x.get("symbol"):
            bid = bid if bid is not None else x.get("bid")
            ask = ask if ask is not None else x.get("ask")
            q_ns = q_ns if q_ns is not None else _quote_ns(x.get("quote_ts_ns", x.get("quote_ns", x.get("q_ns"))))
        x["q"] = [bid, ask, q_ns]
        quotes[x["symbol"]] = x["q"]
        if x.get("quote_source"):
            leg_quote_sources[x["symbol"]] = x.get("quote_source")
        if x.get("iv") is not None:
            leg_iv[x["symbol"]] = x.get("iv")
        if isinstance(x.get("greeks"), dict):
            leg_greeks[x["symbol"]] = x.get("greeks")
        elif x.get("delta") is not None:
            leg_greeks[x["symbol"]] = {
                "delta": x.get("delta"), "gamma": x.get("gamma"), "theta": x.get("theta"),
                "vega": x.get("vega"), "rho": x.get("rho"),
            }
        if x.get("quote_lag_ms") is not None:
            leg_quote_lag_ms[x["symbol"]] = x.get("quote_lag_ms")
    trades = [{"ticker": x["ticker"], "ns": first["ns"], "time": first["time"], "multi": x["multi"], "symbol": x["symbol"], "size": x["size"],
               "money": x["money"], "side": x["side"], "bid": x["q"][0], "ask": x["q"][1]} for x in legs]
    got = cn.group(trades)[0]
    side = SIDES.get(got["lean"], "combo") if first["multi"] else first["side"]
    leg_ns = {x["symbol"]: x["ns"] for x in classify_legs}
    leg_hows = {x["symbol"]: x.get("how", "") for x in classify_legs}
    leg_codes = {x["symbol"]: x.get("codes", "") for x in classify_legs}
    base = got | {"id": min(x["id"] for x in legs), "ns": max(x["ns"] for x in legs), "multi": first["multi"], "side": side, "quotes": quotes,
                  "leg_ns": leg_ns, "leg_hows": leg_hows, "leg_codes": leg_codes,
                  "leg_quote_sources": leg_quote_sources, "leg_iv": leg_iv, "leg_greeks": leg_greeks,
                  "leg_quote_lag_ms": leg_quote_lag_ms,
                  "ultra": any(x["ultra"] for x in legs), "how": next((x["how"] for x in legs if x["how"]), "")}
    got = classify_ocim_v231(base, trade_date=trade_date)
    if not got:
        return got
    if HAS_OCIM_V3 and got.get("multi") and classify_rows and apply_classification:
        try:
            classified = classify_rows(classify_legs)
            if len(classified) == 1:
                group, verdict = classified[0]
                got = apply_classification(got, verdict, classify_legs)
                if got.get("multi") and group.kind != "COMBO":
                    got["ocim_direction"] = "UNKNOWN"
                    got["ocim_tier"] = "U"
                    got["side"] = "unk"
                    got["lean"] = "Unclear"
                    got["ocim_reason"] = verdict.reason_code or group.reason or "PAIRING_UNKNOWN"
                    got["ocim_tag"] = "Multi-leg · ?"
                    got["confidence"] = "NONE"
                    got["confidence_label"] = "无法判定"
                return enforce_display_quote_direction(got)
            if classified and got.get("multi"):
                group, verdict = classified[0]
                got = apply_classification(got, verdict, classify_legs)
                got["ocim_direction"] = "UNKNOWN"
                got["ocim_tier"] = "U"
                got["side"] = "unk"
                got["lean"] = "Unclear"
                got["ocim_reason"] = "COMPETING_CANDIDATES"
                got["ocim_tag"] = "Multi-leg · ?"
                got["confidence"] = "NONE"
                got["confidence_label"] = "无法判定"
                return enforce_display_quote_direction(got)
        except Exception:
            pass
    if fallback_fields and not HAS_OCIM_V3:
        return fallback_fields(got)
    if not got.get("ocim_direction"):
        got = got | {
            "ocim_direction": {"bull": "BULL", "bear": "BEAR", "pin": "NEUT"}.get(got.get("side"), "UNKNOWN"),
            "ocim_tier": got.get("ocim_tier") or ("D" if got.get("side") in ("bull", "bear", "pin") else "U"),
            "ocim_structure": got.get("ocim_structure") or got.get("name") or "",
            "ocim_reason": got.get("ocim_reason") or got.get("reason") or "",
            "ocim_group_id": got.get("ocim_group_id") or "",
            "ocim_tag": got.get("ocim_tag") or ("Multi-leg · ?" if got.get("multi") else ""),
        }
    return enforce_display_quote_direction(got)


def label(text: str) -> str:
    """只写中文：SPLIT 5x → 拆单 5 笔。英文和解释在完整单子里。"""
    out = []
    for tag in text.split(" | "):
        key, _, count = tag.partition(" ")
        out.append(f"{WORDS_OF[key][0]}{' ' + count.rstrip('x') + ' 笔' if count else ''}" if key in WORDS_OF else tag)
    return " · ".join(out)


def notes(text: str) -> str:
    """完整单子下面的中文说明，只解释这张单上出现的标注。"""
    first, out = text.split("\n", 1)[0], []
    for tag in first[first.rfind("[") + 1:].rstrip("]").split(" | "):
        key = tag if tag in WORDS_OF else tag.split(" ")[0]
        if key in WORDS_OF:
            word, more = WORDS_OF[key]
            out.append(f"{tag} = {word}{'：' + more if more else ''}")
    return "\n".join([text, "", *out, "BID = 靠近买价，多半主动卖；ASK = 靠近卖价，多半主动买；MID = 中间，分不清", "DTE = 几天到期；BE = 保本价；Day Vol = 当日成交量；Prev OI = 之前的未平仓量"])


def target(o: dict) -> str:
    """赌停在哪里：蝶式是中间那档，卖跨式是那个行权价，卖宽跨是两个行权价之间。"""
    ks = sorted({x["strike"] for x in o["legs"]})
    return f"赌停在 {ks[len(ks) // 2]:g} 附近" if len(ks) != 2 else f"赌停在 {ks[0]:g}–{ks[1]:g} 之间"


def yuan(v: float) -> str:
    return f"{v / 1e4:,.0f} 万" if v >= 1e5 else f"{v:,.0f} 美元"


def order_line(o: dict, today: date) -> str:
    """每张单下面一句大白话（用户 2026-12-24：简单易懂）；细节点开才看。"""
    legs, lean = o["legs"], o["lean"]
    days = min((date.fromisoformat(x["exp"]) - today).days for x in legs)
    when = "今天到期" if days <= 0 else f"{days} 天到期" if days < 365 else f"{days / 365:.1f} 年到期"
    if not o["multi"]:
        x = legs[0]
        act = o["ocim_acts"][0] if o.get("ocim_acts") else x["act"]
        call, even = x["right"] == "C", x["strike"] + cn.price(x) * (1 if x["right"] == "C" else -1)
        way = f"{'涨过' if call else '跌破'} {even:,.2f}"
        text = {1: f"买 {'Call' if call else 'Put'}，{way} 才赚", -1: f"卖 {'Call' if call else 'Put'}，不{way} 就赚"}.get(act, "买还是卖，分不清")
        return f"{text} · {when}"
    if o["side"] == "pin":
        return f"{target(o)} · {when}"
    if o["name"] in ("Call Spread", "Put Spread", "Vertical Call Spread", "Vertical Put Spread") and lean in ("Bullish", "Bearish") and len(legs) == 2:
        low, high = legs
        call = low["right"] == "C"
        net = abs(cn.price(low) - cn.price(high))
        if 0 < net < high["strike"] - low["strike"]:
            even, paid = low["strike"] + net if call else high["strike"] - net, (lean == "Bullish") == call
            way = f"{'涨过' if call else '跌破'} {even:,.2f}"
            return f"{'付' if paid else '收'} {yuan(net * o['size'] * 100)}，{way + ' 才赚' if paid else '不' + way + ' 就赚'} · {when}"
    word = {"Bullish": "整张偏多", "Bearish": "整张偏空", "Neutral": "不赌涨跌", "Long vol": "赌大涨或大跌", "Away from middle": "赌大涨或大跌"}.get(lean, "分不清")
    return f"{word}{'（估算）' if o.get('tilt') else ''} · {when}"


def known_acts(o: dict) -> list[int] | None:
    """每条腿买 1 / 卖 -1；优先采用 O02 V2.3.1 解析出的动作，其次价差和蝶式按整张判断补齐。有一条分不清 → None。"""
    ocim_acts = o.get("ocim_acts")
    if ocim_acts and len(ocim_acts) == len(o["legs"]) and all(ocim_acts):
        return list(ocim_acts)
    lean, name, n = o["lean"], o["name"], len(o["legs"])
    if name in ("Call Spread", "Put Spread", "Vertical Call Spread", "Vertical Put Spread") and lean in ("Bullish", "Bearish"):
        return [1, -1] if lean == "Bullish" else [-1, 1]
    if n == 3 and lean in ("Pin at middle", "Away from middle"):
        return [1, -1, 1] if lean == "Pin at middle" else [-1, 1, -1]
    acts = [x["act"] for x in o["legs"]]
    return acts if all(acts) else None


def payoff(o: dict, spot: float | None) -> dict | None:
    """到期时的盈亏：折线的转折点和四个数。分不清买卖、或到期日不同 → None。"""
    acts, legs = known_acts(o), o["legs"]
    if not acts or len({x["exp"] for x in legs}) > 1:
        return None

    def at(price: float) -> float:
        return sum(a * x["size"] * 100 * (max((price - x["strike"]) * (1 if x["right"] == "C" else -1), 0) - cn.price(x)) for a, x in zip(acts, legs, strict=True))
    ks = sorted({x["strike"] for x in legs})
    seen = [*ks, spot] if spot else ks
    room = max((max(seen) - min(seen)) * 0.3, max(seen) * 0.03)
    far = ks[-1] * 3
    corner, up, down = [0.0, *ks, far], at(far + 1) - at(far), at(0) - at(1)
    even = [a + (b - a) * at(a) / (at(a) - at(b)) for a, b in zip(corner, corner[1:]) if at(a) * at(b) < 0]
    if len(ks) == 1 or not even:  # 单腿的保本可能在很远的地方，也要画得到
        room = max(room, *(abs(e - k) * 1.4 for e in even for k in ks)) if even else room
    low, high = max(min([*seen, *even]) - room * 0.6, 0.0), max([*seen, *even]) + room * 0.6
    net = -sum(a * x["money"] for a, x in zip(acts, legs, strict=True))
    best, worst = max(map(at, corner)), min(map(at, corner))
    win = "涨越多赚越多" if up > 1e-6 else "跌越多赚越多" if down > 1e-6 and best == at(0) else yuan(max(best, 0))
    lose = "无上限" if up < -1e-6 else "跌越多亏越多" if down < -1e-6 and worst == at(0) else yuan(max(-worst, 0))
    return {"points": [[p, at(p)] for p in [low, *(k for k in ks if low < k < high), high]],
            "stats": [["净收" if net > 0 else "净付", yuan(abs(net))], ["保本", " / ".join(f"{e:,.2f}" for e in even) or "没有"], ["最多赚", win], ["最多亏", lose]]}


def dark_spot(r: dict) -> str:
    """成交在买卖价的哪里。"""
    bid, ask = r.get("q") or (None, None)
    if not (bid and ask and bid < ask):
        return ""
    at = (r["price"] - bid) / (ask - bid)
    return "高过卖价" if at > 1.001 else "低过买价" if at < -0.001 else "靠近卖价" if at > 0.6 else "靠近买价" if at < 0.4 else "中间"


def dark_line(r: dict) -> str:
    where = dark_spot(r)
    return f"{r['size']:,.0f} 股" + (f" · {where}" if where else "")


def leg_details(o: dict, spot: float | None, today: date, volume_map: dict[str, float], oi_map: dict[str, float],
                meta_map: dict | None = None) -> list[dict]:
    """每条腿的完整明细：盘口、位置、报价时间/延迟、OPRA 条件码、Vol/OI、DTE、价内外。"""
    acts = known_acts(o)
    quotes_map = o.get("quotes") or {}
    leg_ns_map = o.get("leg_ns") or {}
    leg_hows_map = o.get("leg_hows") or {}
    out: list[dict] = []
    for i, x in enumerate(o["legs"]):
        sym = x["symbol"]
        price = round(cn.price(x), 2)
        bid, ask, q_ns = _quote_tuple(quotes_map.get(sym))
        if bid is None:
            bid = x.get("bid")
        if ask is None:
            ask = x.get("ask")
        if q_ns is None:
            q_ns = _quote_ns(x.get("quote_ts", x.get("quote_ts_ns", x.get("q_ns"))))
        if q_ns is None and not o.get("multi"):
            q_ns = _quote_ns(o.get("quote_ts"))
        t_ns = leg_ns_map.get(sym, o.get("ns"))
        lag = _lag_ms(t_ns, q_ns)
        dv_raw = volume_map.get(sym)
        oi_raw = oi_map.get(sym)
        day_vol = int(round(dv_raw)) if dv_raw is not None else None
        prev_oi = int(round(oi_raw)) if oi_raw is not None else None
        rec = recorded_meta_for(meta_map, sym, t_ns, cn.price(x), x["size"])
        rec_oi = _pos_num(rec.get("prev_oi"))
        if (prev_oi is None or prev_oi <= 0) and rec_oi is not None and rec_oi > 0:
            prev_oi = int(round(rec_oi))  # option_oi/history 没有时，用录制端启动时读到的 prev_oi
        cum_raw = _pos_num(rec.get("cum_vol"))
        cum_vol = int(cum_raw) if cum_raw is not None else None
        vol_ref = day_vol if day_vol is not None else cum_vol
        vol_gt_oi = bool(vol_ref is not None and prev_oi is not None and prev_oi > 0 and vol_ref > prev_oi)
        vol_oi = round(vol_ref / prev_oi, 4) if vol_ref is not None and prev_oi else None
        size_gt_oi = bool(prev_oi is not None and prev_oi > 0 and x["size"] > prev_oi)
        opening = confirmed_opening(x["size"], prev_oi, cum_vol)
        rec_lag = rec.get("quote_lag_ms")
        dte = (date.fromisoformat(x["exp"]) - today).days
        how_str = leg_hows_map.get(sym) or o.get("how") or ""
        source_map = o.get("leg_quote_sources") or {}
        iv_map = o.get("leg_iv") or {}
        greeks_map = o.get("leg_greeks") or {}
        lag_map = o.get("leg_quote_lag_ms") or {}
        quote_source = source_map.get(sym) or rec.get("quote_source")
        iv = iv_map.get(sym)
        greeks = greeks_map.get(sym) if isinstance(greeks_map.get(sym), dict) else None
        if lag_map.get(sym) is not None:
            rec_lag = lag_map.get(sym)
        out.append({
            "symbol": sym,
            "act": {1: "买", -1: "卖"}.get(acts[i] if acts else x["act"], "?"),
            "exp": x["exp"],
            "exp_short": f"{int(x['exp'][5:7])}/{int(x['exp'][8:])}/{x['exp'][2:4]}",
            "strike": x["strike"],
            "right": x["right"],
            "what": f"{x['strike']:g} {'Call' if x['right'] == 'C' else 'Put'}",
            "size": x["size"],
            "price": price,
            "at": (x["at"] or "—") if nbbo.quote_valid_for_direction(bid, ask, q_ns, t_ns) else "—",
            "quote_ts": q_ns,
            "ns": t_ns,
            "dot": cn.dot(x),
            "bid": round(bid, 4) if bid is not None else None,
            "ask": round(ask, 4) if ask is not None else None,
            "quote_text": f"Bid {bid:.2f} / Ask {ask:.2f}" if (bid is not None and ask is not None and bid >= 0 and ask > bid) else "无报价",
            "quote_pos": quote_pos(price, bid, ask),
            "quote_time": stamp(q_ns) if q_ns is not None else "",
            "quote_lag_ms": int(rec_lag) if rec_lag is not None else lag,
            "quote_lag_text": f"{(int(rec_lag) if rec_lag is not None else lag):+d}ms" if (rec_lag is not None or lag is not None) else "无报价时间",
            "quote_source": quote_source,
            "iv": iv,
            "implied_volatility": iv,
            "delta": None if not greeks else greeks.get("delta"),
            "greeks": greeks,
            "cond_tags": cond_tags_of(how_str, bool(o.get("multi"))),
            "how": how_str,
            "day_vol": day_vol,
            "prev_oi": prev_oi,
            "vol_gt_oi": vol_gt_oi,
            "cum_vol": cum_vol,
            "vol_oi": vol_oi,
            "size_gt_oi": size_gt_oi,
            "confirmed_opening": opening,
            **spread_fields(bid, ask),
            "dte": dte,
            "moneyness": moneyness_of(x["right"], float(x["strike"]), spot),
            "spot": round(spot, 2) if spot is not None else None,
            "prev": x.get("prev"),
            **breakeven_fields(x["right"], float(x["strike"]), price, spot),
        })
    return out


def order_opening_fields(legs: list[dict]) -> dict:
    """整张单：只有每一条腿都确认开仓，整张单才算确认开仓（all_opening_legs 同义）。False 不代表平仓。"""
    flags = [bool(l.get("confirmed_opening")) for l in legs]
    spreads = [l["spread_pct"] for l in legs if l.get("spread_pct") is not None]
    sources = [l.get("quote_source") for l in legs if l.get("quote_source")]
    every = bool(flags) and all(flags)
    return {"confirmed_opening": every, "all_opening_legs": every,
            "spread_pct": max(spreads) if spreads else None, "wide_spread": any(l.get("wide_spread") for l in legs),
            "quote_source": sources[0] if len(set(sources)) == 1 else None,
            "quote_sources": sources}


def slim_order(o: dict, spot: float | None = None, today: date | None = None,
               volume_map: dict[str, float] | None = None, oi_map: dict[str, float] | None = None,
               meta_map: dict | None = None) -> dict:
    """传给页面的一张单（同时携带详细视图所需的置信度、原因与逐腿盘口/延迟/Vol-OI）。"""
    day = today or date.today()
    legs = leg_details(o, spot, day, volume_map or {}, oi_map or {}, meta_map)
    out = {
        "id": o["id"], "ns": o.get("ns"), "time": o["time"], "ticker": o["ticker"],
        "name": NAMES.get(o["name"]) or NAMES.get(o.get("ocim_structure", "")) or f"{len(o['legs'])} 腿组合",
        "name_en": o.get("ocim_structure") or o["name"],
        "lean": o["lean"], "side": o["side"], "multi": o["multi"], "money": o["money"], "ultra": o["ultra"],
        "tag": " · ".join(label(x) for x in (o["how"], o.get("repeat")) if x),
        "cond_tags": cond_tags_of(o.get("how", ""), bool(o.get("multi"))),
        "confidence": o.get("confidence", "NONE"),
        "confidence_label": o.get("confidence_label", CONF_LABELS.get(o.get("confidence", "NONE"), "无法判定")),
        "reason": o.get("reason", ""),
        "vol_gt_oi": any(l["vol_gt_oi"] for l in legs),
        "spot": round(spot, 2) if spot is not None else None,
        "legs": legs,
    }
    out = enforce_display_quote_direction(out | {"quotes": o.get("quotes"), "leg_ns": o.get("leg_ns"), "ns": o.get("ns")})
    # Keep slim side/lean aligned with the display gate; historical files stay untouched.
    ok, tags = _assess_actionable(out | {"how": o.get("how", "")})
    rc = int(o.get("repeat_count") or 0)
    return out | {"actionable": ok, "actionable_tags": tags,
                  "repeat_count": rc if rc >= 2 else 0, "repeat_label": o.get("repeat_label", "") if rc >= 2 else "",
                  "repeat_trend": o.get("repeat_trend", "") if rc >= 2 else "",
                  "floor_roll": is_floor_or_roll(out | {"how": o.get("how", ""), "name": o.get("name", "")}),
                  "is_index": str(o["ticker"]).upper() in INDEX_TICKERS,
                  "is_box_spread": is_box_spread(out | {"name": o.get("name", "")}),
                  "how": o.get("how", ""),
                  "codes": ",".join(sorted({c for v in (o.get("leg_codes") or {}).values() for c in str(v or "").split(",") if c}
                                            | {c for c in str(o.get("codes") or "").split(",") if c})),
                  "ocim_direction": out.get("ocim_direction") or o.get("ocim_direction") or {"bull": "BULL", "bear": "BEAR", "pin": "NEUT"}.get(out.get("side"), "UNKNOWN"),
                  "ocim_tier": o.get("ocim_tier") or "U",
                  "ocim_structure": o.get("ocim_structure") or o.get("name") or "",
                  "ocim_reason": o.get("ocim_reason") or o.get("reason") or "",
                  "ocim_group_id": o.get("ocim_group_id") or "",
                  "ocim_tag": o.get("ocim_tag") or ("Multi-leg · ?" if o.get("multi") else ""),
                  "bid": legs[0]["bid"] if legs else None,
                  "ask": legs[0]["ask"] if legs else None,
                  "quote_ts": legs[0].get("quote_ts") if legs else o.get("quote_ts"),
                  "quote_time": legs[0]["quote_time"] if legs else "",
                  "quote_lag_ms": legs[0]["quote_lag_ms"] if legs else None,
                  "iv": legs[0].get("iv") if legs else None,
                  "implied_volatility": legs[0].get("implied_volatility") if legs else None,
                  "delta": legs[0].get("delta") if legs else None,
                  "greeks": legs[0].get("greeks") if legs else None,
                  } | order_opening_fields(legs)


def slim_dark(r: dict) -> dict:
    q = r.get("q")
    bid, ask = (q[0], q[1]) if isinstance(q, (list, tuple)) and len(q) >= 2 else (None, None)
    return ({k: r.get(k) for k in ("id", "ns", "time", "ticker", "price", "size", "money", "when", "side", "ultra")}
            | {"line": dark_line(r), "bid": bid, "ask": ask, "prev": r.get("prev"), "tick_side": r.get("tick_side"),
               "quote_source": r.get("quote_source"), "close_ref": r.get("close_ref"),
               "last_tick_dir": r.get("last_tick_dir"), "dir_source": r.get("dir_source"),
               "dir_confidence": r.get("dir_confidence"), "prev_ns": r.get("prev_ns"),
               "quote_ts": r.get("quote_ts"), "quote_age_s": r.get("quote_age_s"),
               "conditions": r.get("conditions"),
               "trade_id": tape_trade_id(r.get("trade_id")),
               "exchange": r.get("exchange") or "",
               "at": (r.get("at").isoformat() if hasattr(r.get("at"), "isoformat") else r.get("at"))}
            | dark_delay_fields(r))


# ---------- 实时窗口分析 v2（暗池关键价位、连击、场内/展期标记、期权墙）----------
REPEAT_FLOW_NS = 15 * 60 * 1_000_000_000  # 连击：同一合约 15 分钟内
INDEX_TICKERS = frozenset({"SPX", "SPXW", "VIX", "VIXW", "NDX", "NDXP", "RUT", "RUTW", "XSP"})  # 「排除指数」
GEX_JSON = "gex_levels.json"  # scripts/refresh_gex_walls.py 生成（可选）


def dark_level_step(price: float) -> float:
    """暗池价位聚类的格子宽度：≤20 美元的股票 0.05；其余取 0.10 与 0.1% 中较大的。"""
    if price <= 20:
        return 0.05
    return max(0.10, round(price * 0.001, 4))


def dark_top_levels(rows: list[dict], spot: float | None = None, limit: int = 5) -> list[dict]:
    """一个标的的暗池大单按成交价位聚类，返回累计金额最大的几个价位（Cheddar Flow Dark Pool Levels 风格）。

    每项：price（按股数加权的平均成交价）、usd、shares、count、pct_vs_spot（相对现价的百分比距离，没有现价时为 None）。
    """
    if not rows:
        return []
    ref = spot if spot and spot > 0 else float(sorted(float(r["price"]) for r in rows)[len(rows) // 2])
    step = dark_level_step(ref)
    groups: dict[int, dict] = {}
    for r in rows:
        px, size = float(r["price"]), float(r.get("size") or 0.0)
        g = groups.setdefault(int(round(px / step)), {"usd": 0.0, "shares": 0.0, "count": 0, "px_shares": 0.0, "px_sum": 0.0})
        g["usd"] += float(r.get("money") or px * size)
        g["shares"] += size
        g["count"] += 1
        g["px_shares"] += px * size
        g["px_sum"] += px
    out = []
    for g in groups.values():
        price = g["px_shares"] / g["shares"] if g["shares"] > 0 else g["px_sum"] / g["count"]
        out.append({"price": round(price, 2), "usd": round(g["usd"], 2), "shares": int(round(g["shares"])), "count": g["count"],
                    "pct_vs_spot": round((price / spot - 1) * 100, 2) if spot and spot > 0 else None})
    out.sort(key=lambda x: (-x["usd"], -x["count"], x["price"]))
    return out[:limit]


def _repeat_keys(o: dict) -> list[tuple]:
    # 固定按合约排序：用无序集合时，多条腿的单子每次开机可能显示不同的连击箭头
    return sorted({(o["ticker"], str(l.get("exp") or ""), float(l.get("strike") or 0.0), str(l.get("right") or "")) for l in o.get("legs") or []})


def _same_direction(a: dict, b: dict) -> bool:
    """两张单方向一致：都判出偏多/偏空/赌停位时必须相同；有一张方向不明时只看是不是同一合约。"""
    sa, sb = a.get("side"), b.get("side")
    if sa in ("bull", "bear", "pin") and sb in ("bull", "bear", "pin"):
        return sa == sb
    return True


def _leg_fill(o: dict, key: tuple) -> float | None:
    """这张单里对应合约（到期日+行权价+Call/Put）那条腿的成交价。"""
    for l in o.get("legs") or []:
        if (o["ticker"], str(l.get("exp") or ""), float(l.get("strike") or 0.0), str(l.get("right") or "")) == key:
            try:
                px = float(cn.price(l))
            except Exception:  # noqa: BLE001
                px = _num(l.get("price"))
            return px if px is not None and px == px else None
    return None


def repeat_trend_of(prices: list[float | None]) -> str:
    """一组按时间先后排的成交价：一路不降且最后更高 → up（追价）；一路不升且最后更低 → down（砸盘）；否则 ""。"""
    if len(prices) < 2 or any(p is None for p in prices):
        return ""
    eps = 1e-9
    if prices[-1] > prices[0] + eps and all(b >= a - eps for a, b in zip(prices, prices[1:])):
        return "up"
    if prices[-1] < prices[0] - eps and all(b <= a + eps for a, b in zip(prices, prices[1:])):
        return "down"
    return ""


def mark_repeat_flow(orders: list[dict], window_ns: int = REPEAT_FLOW_NS) -> None:
    """连击：同一合约（代码+到期日+行权价+Call/Put）在 15 分钟滚动窗口内出现 ≥2 张同向大单。

    给每张单写 repeat_count（所在合约 15 分钟内同向大单的最多张数，含自己；不够 2 张记 0）和 repeat_label（如「连击 x3」）。
    再按时间先后看这一串的成交价：一笔比一笔高 → repeat_trend="up"，标签「↑ 追价连击 xN」；
    一笔比一笔低 → repeat_trend="down"，标签「↓ 砸盘连击 xN」（Unusual Whales AscendingFill / DescendingFill 风格）。
    """
    by: dict[tuple, list[dict]] = defaultdict(list)
    for o in orders:
        o["repeat_count"], o["repeat_label"], o["repeat_trend"] = 0, "", ""
        for k in _repeat_keys(o):
            by[k].append(o)
    best: dict[int, tuple[int, str]] = {}
    for key, hits in by.items():
        if len(hits) < 2:
            continue
        hits.sort(key=lambda o: int(o.get("ns") or 0))
        for o in hits:
            ns = int(o.get("ns") or 0)
            near = [h for h in hits if abs(int(h.get("ns") or 0) - ns) <= window_ns and _same_direction(o, h)]
            if len(near) >= 2 and len(near) > o["repeat_count"]:
                o["repeat_count"] = len(near)
                best[id(o)] = (len(near), repeat_trend_of([_leg_fill(h, key) for h in near]))
    for o in orders:
        if o["repeat_count"] >= 2:
            trend = best.get(id(o), (0, ""))[1]
            o["repeat_trend"] = trend
            word = {"up": "↑ 追价连击", "down": "↓ 砸盘连击"}.get(trend, "连击")
            o["repeat_label"] = f"{word} x{o['repeat_count']}"
        else:
            o["repeat_count"], o["repeat_trend"] = 0, ""


def is_floor_or_roll(row: dict) -> bool:
    """场内/对敲（FLOOR、CROSS、场内、对敲）或展期/移仓（名字、标签里有 Roll、展期、移仓）。row 可以是原始单或 slim_order。"""
    legs = row.get("legs") or []
    if _is_floor_or_cross(row, legs):
        return True
    texts = [str(row.get("how") or ""), str(row.get("tag") or ""), str(row.get("name") or ""), str(row.get("name_en") or "")]
    texts += [str(x) for x in row.get("cond_tags") or []]
    for leg in legs:
        texts.append(str(leg.get("how") or ""))
    joined = " ".join(texts).upper()
    return "ROLL" in joined or "展期" in joined or "移仓" in joined


def _num(v) -> float | None:
    try:
        f = float(v)
    except (TypeError, ValueError):
        return None
    return None if f != f else f


def _wall_entry(ticker: str, spot, net_gex, flip, call_wall, put_wall, as_of, source) -> dict | None:
    cw, pw, gf, gex = _num(call_wall), _num(put_wall), _num(flip), _num(net_gex)
    if cw is None and pw is None and gf is None:
        return None
    return {"ticker": ticker, "spot": _num(spot), "call_wall": cw, "put_wall": pw, "gamma_flip": gf, "net_gex": gex,
            "regime": "" if gex is None else ("正Gamma 震荡" if gex >= 0 else "负Gamma 放大"),
            "as_of": str(as_of or ""), "source": source}


def load_gex_walls(root, use_cache: bool = True) -> dict[str, dict]:
    """读仓库里已有的免费期权墙数据，不联网、不花钱。任何文件缺失或损坏都跳过，绝不让窗口出错。

    优先级（同一标的取日期最新的）：
    1. data/gex_levels.json（scripts/refresh_gex_walls.py 生成，含 Call 墙、Put 墙、Gamma 翻转位）
    2. data/options_daily/<日期>.csv（每日核心池：GEX、翻转位、call墙、put墙）
    3. data/options_chain/<代码>.csv（每日汇总：Call墙、Put墙、GEX；没有翻转位）
    """
    from pathlib import Path
    import csv
    import json as _json

    root = Path(root)
    best: dict[str, dict] = {}

    def put(e: dict | None, rank: int) -> None:
        if not e:
            return
        old = best.get(e["ticker"])
        if old is None or (e["as_of"], rank) > (old["as_of"], old["_rank"]):
            best[e["ticker"]] = e | {"_rank": rank}

    try:
        p = root / "data" / GEX_JSON
        if use_cache and p.is_file():
            doc = _json.loads(p.read_text(encoding="utf-8-sig"))
            walls = doc.get("walls", doc) if isinstance(doc, dict) else {}
            day = doc.get("as_of", "") if isinstance(doc, dict) else ""
            for t, w in (walls.items() if isinstance(walls, dict) else []):
                if isinstance(w, dict):
                    put(_wall_entry(str(t).upper(), w.get("spot"), w.get("net_gex"), w.get("gamma_flip"), w.get("call_wall"),
                                    w.get("put_wall"), w.get("as_of") or day, "gex_levels.json"), 3)
    except Exception:  # noqa: BLE001
        pass
    try:
        files = sorted((root / "data" / "options_daily").glob("*.csv"))
        for p in files[-10:]:
            with open(p, encoding="utf-8-sig", newline="") as f:
                for r in csv.DictReader(f):
                    t = str(r.get("代码") or "").strip().upper()
                    if t and not str(r.get("问题") or "").strip():
                        put(_wall_entry(t, r.get("收盘"), r.get("GEX"), r.get("翻转位"), r.get("call墙"), r.get("put墙"),
                                        r.get("日期") or p.stem, "options_daily"), 2)
    except Exception:  # noqa: BLE001
        pass
    try:
        for p in (root / "data" / "options_chain").glob("*.csv"):
            t = p.stem.upper()
            if t in best and best[t]["_rank"] >= 2:
                continue
            with open(p, encoding="utf-8-sig", newline="") as f:
                rows = list(csv.DictReader(f))
            for r in reversed(rows[-5:]):
                e = _wall_entry(t, r.get("现价"), r.get("GEX"), None, r.get("Call墙"), r.get("Put墙"), r.get("日期"), "options_chain")
                if e:
                    put(e, 1)
                    break
    except Exception:  # noqa: BLE001
        pass
    for e in best.values():
        e.pop("_rank", None)
    return best


# ---------- UW 细节：箱式借贷、暗池延迟上报、Breakeven / OTM% ----------
BOX_WORDS = ("箱式", "BOX", "借贷")


def is_box_spread(row: dict) -> bool:
    """箱式借贷单（Box Spread）：名字里有「箱式」「Box」「借贷」。这类单是机构借钱/放贷，不赌方向。"""
    text = " ".join(str(row.get(k) or "") for k in ("name", "name_en", "ocim_structure")).upper()
    return any(w in text for w in BOX_WORDS)


DARK_LATE_CODES = frozenset({"Z", "L", "U", "P"})  # Sold Out of Sequence / Sold Last / Extended hours out of sequence / Prior Reference Price
DARK_DELAY_MIN = 5.0  # 上报比成交晚 ≥5 分钟算延迟上报


def dark_delay_fields(r: dict) -> dict:
    """暗池延迟上报：report_delay_min（上报时间 − 成交时间，分钟；只有两个时间都有时才算），
    is_delayed（延迟 ≥5 分钟，或带延迟/乱序上报条件码 Z、L、U、P），delay_label（如「延迟上报 +45m」）。"""
    delay = _num(r.get("report_delay_min"))
    trade_ns, report_ns = r.get("trade_ns") or r.get("ns"), r.get("report_ns")
    if delay is None and report_ns and trade_ns:
        delay = (int(report_ns) - int(trade_ns)) / 60e9
    conds = r.get("conditions") or r.get("codes") or []
    if isinstance(conds, str):
        conds = [c.strip() for c in conds.replace(",", " ").split()]
    late = bool(DARK_LATE_CODES.intersection(str(c).strip().upper() for c in conds))
    delayed = bool((delay is not None and delay >= DARK_DELAY_MIN) or late)
    label_ = ""
    if delayed:
        label_ = f"延迟上报 +{int(round(delay))}m" if delay is not None and delay >= DARK_DELAY_MIN else "延迟上报"
    return {"report_delay_min": round(delay, 1) if delay is not None else None, "is_delayed": delayed, "delay_label": label_}


WIDE_SPREAD_PCT = 0.15  # 买卖价差超过中间价的 15%，方向判断置信度较低（只标记，不删单）


def _pos_num(v) -> float | None:
    try:
        f = float(v)
    except (TypeError, ValueError):
        return None
    return f if f == f else None  # NaN → None


def confirmed_opening(size, prev_oi, cum_vol=None) -> bool:
    """Unusual Whales 官方「确认开仓」：size > prev_oi - (cum_vol - size)（等价于 cum_vol > prev_oi）。
    没有 cum_vol 时退回 size > prev_oi。为 False 只表示「无法确认开仓」，绝不代表平仓。"""
    size, prev_oi = _pos_num(size), _pos_num(prev_oi)
    if size is None or prev_oi is None or prev_oi <= 0 or size <= 0:
        return False
    cum = _pos_num(cum_vol)
    if cum is None:
        return size > prev_oi
    if cum < size:
        return False
    return size > prev_oi - (cum - size)


def spread_fields(bid, ask) -> dict:
    """spread_pct = (ask - bid) / mid；bid、ask 缺失或无效时 spread_pct=None、wide_spread=False。"""
    bid, ask = _pos_num(bid), _pos_num(ask)
    if bid is None or ask is None or not (bid > 0 and ask > bid):
        return {"spread_pct": None, "wide_spread": False}
    pct = (ask - bid) / ((bid + ask) / 2)
    return {"spread_pct": round(pct, 4), "wide_spread": pct > WIDE_SPREAD_PCT}


def index_recorded_meta(meta: dict | None) -> dict:
    """录制端 meta（按 sides.key）→ 另建 (合约, 成交 ns, 张数) 索引，价格小数写法不同也能对上。"""
    out: dict = {}
    for k, v in (meta or {}).items():
        if not isinstance(v, dict):
            continue
        out[k] = v
        try:
            out[(str(v["symbol"]), int(v["trade_ns"]), int(v["size"]))] = v
        except (KeyError, TypeError, ValueError):
            parts = str(k).split("|")
            if len(parts) == 4:
                try:
                    out[(parts[0], int(parts[1]), int(float(parts[3])))] = v
                except ValueError:
                    pass
    return out


def recorded_meta_for(meta_map: dict | None, symbol: str, ns: int | None, price: float, size) -> dict:
    if not meta_map or ns is None:
        return {}
    got = meta_map.get(sides.key(symbol, int(ns), float(price), size))
    if got is None:
        got = meta_map.get((symbol, int(ns), int(size)))
    return got if isinstance(got, dict) else {}


def breakeven_fields(right: str, strike: float, price: float | None, spot: float | None) -> dict:
    """单条腿的 Breakeven（Call = 行权价 + 权利金，Put = 行权价 − 权利金）、OTM% / ITM%、以及现价到 Breakeven 的距离。"""
    out = {"breakeven": None, "moneyness_pct": None, "moneyness_label": "", "breakeven_pct": None, "breakeven_move": ""}
    if price is None:
        return out
    be = strike + price if right == "C" else strike - price
    out["breakeven"] = round(be, 2)
    if not spot or spot <= 0:
        return out
    otm = ((strike - spot) if right == "C" else (spot - strike)) / spot * 100  # 正 = 价外
    out["moneyness_pct"] = round(otm, 2)
    out["moneyness_label"] = "ATM" if abs(otm) < 0.5 else f"{'OTM' if otm > 0 else 'ITM'} {abs(otm):.1f}%"
    mv = (be / spot - 1) * 100
    out["breakeven_pct"] = round(mv, 2)
    out["breakeven_move"] = f"需涨 +{mv:.1f}%" if mv > 0.05 else f"需跌 {mv:.1f}%" if mv < -0.05 else "已在 Breakeven"
    return out


DEMO_GEX_WALLS = {  # 演示用的假期权墙（只在 --demo 且仓库里没有该标的数据时使用）
    "TSLA": {"spot": 432.0, "call_wall": 450.0, "put_wall": 400.0, "gamma_flip": 415.0, "net_gex": 2.6e8},
    "NVDA": {"spot": 140.0, "call_wall": 150.0, "put_wall": 130.0, "gamma_flip": 136.0, "net_gex": 1.7e8},
    "SPY": {"spot": 595.0, "call_wall": 600.0, "put_wall": 585.0, "gamma_flip": 590.0, "net_gex": 4.1e9},
    "SPX": {"spot": 5950.0, "call_wall": 6000.0, "put_wall": 5800.0, "gamma_flip": 5875.0, "net_gex": -1.2e9},
    "QQQ": {"spot": 518.0, "call_wall": 525.0, "put_wall": 505.0, "gamma_flip": 512.0, "net_gex": 1.1e9},
}


def demo_gex_walls() -> dict[str, dict]:
    return {t: _wall_entry(t, w["spot"], w["net_gex"], w["gamma_flip"], w["call_wall"], w["put_wall"], "演示", "demo")
            for t, w in DEMO_GEX_WALLS.items()}


class Book:
    """去重后的大单。同一 trade id，或同一 (ts, symbol, price, size, exchange)，只留一笔。"""

    def __init__(self):
        self.rows, self.lock, self.seq = {}, threading.Lock(), 0
        self._bases: dict[tuple, list[tuple]] = {}  # 期权：(合约, 时间, 价格, 张数) → 已有的键
        self._dark_ids: dict[tuple[str, str], tuple] = {}  # 暗池：(代码, trade id) → 已有的键
        self._dark_comp: dict[tuple, tuple] = {}  # 暗池：(代码, ns, 价格, 股数) → 已有的键
        self._dark_by_ticker: dict[str, list[dict]] = {}
        self.changed = 0  # 有新单或改了方向就加一，用来决定要不要重新合成

    def add(self, found: list[tuple[tuple, dict]]) -> list[dict]:
        fresh, merged = [], False
        with self.lock:
            seen: set[tuple] = set()
            for key, row in found:
                if self._merge_venueless_unlocked(key, row):
                    merged = True
                    seen.add(key)
                    continue
                if key in seen:
                    existing = self._match_unlocked(key, row)
                    if existing is not None and is_dark_print(row):
                        merge_dark_row(existing, row)
                        self._reindex_dark_unlocked(existing)
                    continue
                seen.add(key)
                existing = self._match_unlocked(key, row)
                if existing is not None:
                    if is_dark_print(row):
                        merge_dark_row(existing, row)
                        self._reindex_dark_unlocked(existing)
                    continue
                full = (*key, 1)
                if full not in self.rows:
                    self.seq += 1
                    stored = {**row, "id": self.seq}
                    self.rows[full] = stored
                    fresh.append(stored)
                    base = option_print_base(row)
                    if base is not None:
                        self._bases.setdefault(base, []).append(full)
                    self._index_dark_unlocked(full, stored)
            self.changed += bool(fresh or merged)
        return fresh

    def _merge_venueless_unlocked(self, key: tuple, row: dict) -> bool:
        """存档里的期权成交没有交易所，和带交易所的同一笔合并。

        只在恰好一边缺交易所时合并；两边交易所都有且不同，是两笔真实成交，都保留。
        """
        if (*key, 1) in self.rows:
            return False
        base = option_print_base(row)
        venue = str(row.get("exchange") or "") if base is not None else ""
        for full in self._bases.get(base, ()) if base is not None else ():
            stored = self.rows.get(full)
            if stored is None or bool(str(stored.get("exchange") or "")) == bool(venue):
                continue
            merge_option_row(stored, row)
            if venue:  # 补上交易所后换成完整的键，之后别的交易所的同价成交才不会被吞掉
                new = (*key, 1)
                self.rows[new] = self.rows.pop(full)
                self._bases[base] = [new if k == full else k for k in self._bases[base]]
            return True
        return False

    def _index_dark_unlocked(self, full: tuple, row: dict) -> None:
        if not is_dark_print(row):
            return
        ticker = str(row.get("ticker") or "")
        tid = tape_trade_id(row.get("trade_id"))
        if tid:
            self._dark_ids[(ticker, tid)] = full
        try:
            self._dark_comp[(ticker, int(row.get("ns") or 0), float(row.get("price") or 0), float(row.get("size") or 0))] = full
        except (TypeError, ValueError):
            pass
        bucket = self._dark_by_ticker.setdefault(ticker, [])
        if not any(item is row for item in bucket):
            bucket.append(row)

    def _reindex_dark_unlocked(self, row: dict) -> None:
        ticker = str(row.get("ticker") or "")
        try:
            full = self._dark_comp.get((ticker, int(row.get("ns") or 0), float(row.get("price") or 0), float(row.get("size") or 0)))
        except (TypeError, ValueError):
            full = None
        if full is None:
            tid = tape_trade_id(row.get("trade_id"))
            full = self._dark_ids.get((ticker, tid)) if tid else None
        if full is not None:
            self._index_dark_unlocked(full, row)

    def _unindex_dark_unlocked(self, full: tuple, row: dict) -> None:
        if not is_dark_print(row):
            return
        ticker = str(row.get("ticker") or "")
        tid = tape_trade_id(row.get("trade_id"))
        if tid and self._dark_ids.get((ticker, tid)) == full:
            self._dark_ids.pop((ticker, tid), None)
        try:
            comp = (ticker, int(row.get("ns") or 0), float(row.get("price") or 0), float(row.get("size") or 0))
            if self._dark_comp.get(comp) == full:
                self._dark_comp.pop(comp, None)
        except (TypeError, ValueError):
            pass
        bucket = self._dark_by_ticker.get(ticker)
        if bucket:
            self._dark_by_ticker[ticker] = [item for item in bucket if item is not row]

    def dark_rows_for(self, symbol: str) -> list[dict]:
        with self.lock:
            return list(self._dark_by_ticker.get(str(symbol), ()))

    def _match_unlocked(self, key: tuple, row: dict) -> dict | None:
        full = (*key, 1)
        if full in self.rows:
            return self.rows[full]
        if not is_dark_print(row) or row.get("ns") is None:
            return None
        ticker = str(row.get("ticker") or "")
        tid = tape_trade_id(row.get("trade_id"))
        if tid:
            found = self._dark_ids.get((ticker, tid))
            stored = self.rows.get(found) if found is not None else None
            if stored is not None and dark_rows_match(stored, row):
                return stored
        try:
            found = self._dark_comp.get((ticker, int(row.get("ns") or 0), float(row.get("price") or 0), float(row.get("size") or 0)))
        except (TypeError, ValueError):
            found = None
        stored = self.rows.get(found) if found is not None else None
        if stored is not None and dark_rows_match(stored, row):
            return stored
        return None

    def drop(self, key: tuple) -> None:
        with self.lock:
            for full in [k for k in self.rows if k[:-1] == key]:
                stored = self.rows.pop(full)
                self._unindex_dark_unlocked(full, stored)
                base = option_print_base(stored)
                left = [k for k in self._bases.get(base, ()) if k != full]
                if left:
                    self._bases[base] = left
                else:
                    self._bases.pop(base, None)

    def drop_matching(self, pred) -> int:
        dropped = 0
        with self.lock:
            for full in [k for k, row in self.rows.items() if pred(row)]:
                stored = self.rows.pop(full)
                self._unindex_dark_unlocked(full, stored)
                base = option_print_base(stored)
                left = [k for k in self._bases.get(base, ()) if k != full]
                if left:
                    self._bases[base] = left
                elif base is not None:
                    self._bases.pop(base, None)
                dropped += 1
            self.changed += bool(dropped)
        return dropped

    def all(self) -> list[dict]:
        with self.lock:
            return sorted(self.rows.values(), key=lambda r: (-r["ns"], -r["id"]))

    def option_prints(self, records: list[dict]) -> list[dict]:
        """Rows for exactly these (symbol, execution_ts, price, size). Never scans the book."""
        out = []
        with self.lock:
            for rec in records or ():
                base = option_print_base({**rec, "ns": rec.get("execution_ts")})
                for full in self._bases.get(base, ()) if base is not None else ():
                    row = self.rows.get(full)
                    if row is not None:
                        out.append(row)
        return out


class Tape:
    def __init__(self, dark_names: list[str]):
        self.dark_names = list(dark_names)
        self.option_names = list(lm.OPTIONS)  # 默认仍扫原来的期权名单；窗口会改成当前监控名单
        self.root_of = dict(ROOT_OF)
        self._names_lock = threading.RLock()
        self.multi, self.void = set(), set()
        self.how: dict[str, str] = {}  # 条件码 → 怎么成交的
        self.index: list[dict] = []
        self.ok: dict[str, float] = {}  # 每个环节最近一次成功的时间
        self.err: dict[str, str] = {}
        self.health = StreamHealth()
        self._opt_load_day = None
        self._option_index_ok = True
        self._option_index_error = ""
        self.quote_engine = None
        try:
            from quant_lab.live_quote_engine import LiveQuoteEngine
            self.quote_engine = LiveQuoteEngine(self)
        except Exception:
            self.quote_engine = None
        self.archive = self.snapshots = None  # 读私库存档、读 GitHub 盘中录制；由 live_window 提供，没有也能用
        self.archive_list = None  # 列出私库已有交易日；没有也能用
        self.option_fallback_day = self.dark_fallback_day = None
        self.nbbo_dir = None  # 本机 sidecar 目录；live_window 设置。历史回看只读对应交易日
        self.nbbo_tape_dir = None  # change-only quote tape; raw quotes stay on disk
        self.ocim01_dir = None  # OCIM-01 明细 sidecar；不改展示门槛和原始 CSV
        self.dark_dir = None  # 本机暗池 sidecar；重启后立刻恢复当前 23 小时交易日的 ≥$1M 大单
        self.dark_dir_cache = dsr.DirCache()  # 历史 NBBO / tick / 收盘参照缓存；live_window 可改到磁盘目录
        self.replay_history = False  # True = 历史回看，禁止用实时快照给旧成交补报价
        self.rest_snapshots = RestSnapshotCache()
        self._allow_rest_snapshot = True  # 重启从 OCIM-01 回补时关掉，避免用此刻快照填旧成交
        self._persist_lock = threading.Lock()
        self._fallback_lock = threading.Lock()
        self._nbbo_dirty = False
        self._ocim01_dirty = False
        self._dark_dirty = False
        self.reset_stock(None, None)
        self.reset_option(None, None)

    def snapshot_names(self) -> tuple[list[str], list[str], dict[str, str]]:
        with self._names_lock:
            return list(self.dark_names), list(self.option_names), dict(self.root_of)

    def set_watchlist(self, symbols: list[str]) -> None:
        """窗口增删股票后立刻改内存名单：暗池和期权下一轮就按新名单取数，不用重启。"""
        names = [str(s).strip().upper() for s in symbols or [] if str(s).strip()]
        names = [s for s in dict.fromkeys(names) if "/" not in s]  # BTC/USD 这类加密货币不走 SIP / OPRA
        dark = [s for s in names if s not in NO_STOCK]
        with self._names_lock:
            self.option_names = names
            self.dark_names = dark
            self.root_of = roots_for(names)

    def reset_stock(self, day: str | None, bounds) -> None:
        self.day, self.bounds, self.dark, self.dark_done = day, bounds, Book(), set()
        self.dark_sync: str | None = None
        self.dark_fallback_day = None
        self.colorless: list[dict] = []  # 还没查报价的暗池单
        self.dark_prints: dict[str, list[tuple[int, float]]] = {}  # 每股全部成交 (ns, price)，按时间排序，供 tick 规则
        self.dark_prints_lock = threading.Lock()
        self._dark_poll_cursor: dict[str, pd.Timestamp] = {}  # 每股最近一次成功轮询的终点
        self._dark_poll_origin: dict[str, pd.Timestamp] = {}  # 尚未成功过时，记住第一次要补的起点
        self._dark_backfill_from: dict[str, pd.Timestamp] = {}  # 回补失败后从已完成页继续
        self._dark_backfill_error: dict[str, str] = {}
        self._dark_carry_day: str | None = None
        if day:
            self.load_dark_sidecar(day)
            self._carry_previous_dark_if_before_open()

    def reset_option(self, day: str | None, bounds) -> None:
        # Commit opt_day only after the day index loads. A failed load must be
        # retried; otherwise prepare() thinks the day is ready and the options
        # list stays empty while the HTTP port still looks healthy.
        self.opt_bounds, self.options = bounds, Book()
        self.option_sync: str | None = None
        self.option_fallback_day = None
        self.known: dict[str, float] = {}  # 已经从开盘补过的合约
        self.quotes: dict[str, deque] = defaultdict(deque)  # time-ordered; trimmed by quote_ts, not last-N
        self.trade_causal_quotes: OrderedDict[str, dict] = OrderedDict()
        self.quote_sizes: dict[str, tuple] = {}
        self.quote_watch: set[str] = set()  # 组合腿合约：出现后记报价，空闲或超过上限就拿掉
        self.quote_watch_seen: dict[str, int] = {}
        self._watch_prune_at = 0.0
        self._quote_tape_last: dict[str, dict] = {}
        self._quote_tape_pending: list[dict] = []
        self._quote_tape_lock = threading.Lock()
        self.prewarmed: set[str] = set()  # 近月 ATM 预热合约，成交前就要占报价名额
        self.prewarmed_leaps: set[str] = set()  # 季月 LEAPS / ±30% 预热，不挤掉动态大单
        self.quote_lru = nbbo.QuoteLru()
        self._ocim01_quote_index: dict[tuple, dict] = {}
        self._ocim01_quote_index_ready = False
        self._ocim01_quote_index_lock = threading.Lock()
        self._quotes_lock = threading.RLock()
        self._quote_gen = 0
        self._unk_symbols: set[str] = set()
        self._unk_quote_gen = 0
        self._slim_option_cache: dict[int, tuple[tuple, dict]] = {}
        self._option_total_cache: tuple | None = None
        self._dark_total_cache: tuple | None = None
        self._dark_slim_cache: tuple | None = None
        self._on_display_update = None
        self._combined_row_ids: set[int] = set()
        self._combine_cost = 0.0
        self._pair_memo: dict[tuple, list[tuple[int, ...]]] = {}
        self._companion_ids: dict[tuple, int] = {}
        self._combine_lock = threading.RLock()
        self.bad_orders: dict = {}  # 处理出错、没能完整显示的单子
        self._orders_by_sym: dict[str, list[dict]] = defaultdict(list)
        self._order_rev: dict[int, int] = {}
        self._order_rev_seq = 0
        self.persisted_nbbo: dict[str, dict] = {}
        self.pit: dict[str, list] = defaultdict(list)  # PIT IV/Greeks snapshots, quote_ts ordered
        self.rest_fallback_quotes: dict[str, dict] = {}
        self.ocim01 = DiskOcimBook(self) if HAS_OCIM01 and DiskOcimBook else (RecordBook() if HAS_OCIM01 and RecordBook else None)
        self._ocim01_saved_at = 0.0
        self._ocim01_loaded_day = None
        self._ocim01_persisted_keys: set[tuple] = set()
        self._ocim01_restored_keys: set[tuple] = set()  # 重启从 sidecar 回补的成交，禁止再用此刻 REST 快照
        self._prewarm_i = 0
        self._nbbo_saved_at = 0.0
        self._dark_saved_at = 0.0
        self.recorded: dict[str, list] = {}
        self.recorded_meta: dict = {}  # 录制端 meta（quote_source / prev_oi / cum_vol），旧快照没有就是空
        self.paths: dict[str, pd.Series] = {}
        self.ratio: dict[str, float] = {}
        self.premium: dict[str, float] = {}
        self.traded: dict[str, dict[str, float]] = {}  # 今天有成交的全部合约，提前记它们的报价
        self.volume: dict[str, float] = {}
        self.oi: dict[str, float] = {}
        self.orders, self.tickets, self.made, self.cache = [], {}, (-1, 0.0, -1), {}
        self._pair_memo, self._companion_ids = {}, {}
        self.market_ns = 0
        self.lag: deque = deque(maxlen=200)
        self.opt_prints: dict[str, list[tuple[int, float]]] = {}  # 每个期权合约 ≥20 万的成交 (ns, price)，供单腿 tick 规则
        if not day:
            self.opt_day = None
            self._option_index_ok = True
            self._option_index_error = ""
            return
        self._opt_load_day = str(day)[:10]
        delay = 0.15
        last_exc: Exception | None = None
        try:
            for attempt in range(4):
                try:
                    self.load_ocim01_sidecar(day)
                    self.load_nbbo_sidecar(day)
                    if not self.replay_history:
                        self.restore_option_prints_from_ocim01()
                        self.restore_option_prints_from_nbbo(day)
                        self.apply_persisted_nbbo()
                        self.hydrate_ocim01_quotes()
                    last_exc = None
                    break
                except Exception as exc:  # noqa: BLE001
                    last_exc = exc
                    if attempt < 3:
                        time.sleep(delay)
                        delay *= 2
            if last_exc is not None:
                self.opt_day = None
                self._option_index_ok = False
                self._option_index_error = f"{type(last_exc).__name__}: {last_exc}"[:160]
                self.err["期权索引"] = self._option_index_error
                return
            self.opt_day = day
            self._option_index_ok = True
            self._option_index_error = ""
            self.err.pop("期权索引", None)
        finally:
            self._opt_load_day = None

    # ---------- 期权 ----------
    def scan_chain(self, root: str) -> None:
        from quant_lab.alpaca_tier import option_feed
        got = of.chain(root, self.opt_day, lm.session(), feed=option_feed())
        self.traded[root] = {c: v["premium"] for c, v in got.items()}
        self.volume |= {c: v["volume"] for c, v in got.items()}
        self.premium |= {c: v["premium"] for c, v in got.items() if v["premium"] >= of.BIG}
        ticker = self.snapshot_names()[2].get(root, root)
        spot = self.latest_spot(ticker)
        ranked = []
        for symbol in got:
            dte = nbbo.contract_dte(symbol, self.opt_day)
            dist = nbbo.contract_strike_distance(symbol, spot)
            ranked.append((
                9_999 if dte is None else max(0, int(dte)),
                9.0 if dist is None else float(dist),
                symbol,
            ))
        ranked.sort()
        for _dte, dist, symbol in ranked[: nbbo.PER_TICKER_RESERVE]:
            if dist <= nbbo.PREWARM_STRIKE_BAND_WIDE:
                self.note_quote_watch(symbol, self.market_ns or time.time_ns())
                self.prewarmed.add(symbol)

    def classify_single_leg(self, row: dict) -> str:
        """Single-leg #401: ≥60% buy, ≤40% sell. Tick is a note only. Never fabricates."""
        q = row.get("q") or [None, None, None]
        bid, ask, q_ns = _quote_tuple(q)
        if not nbbo.quote_valid_for_direction(bid, ask, q_ns, row.get("ns")):
            bid = ask = q_ns = None
        how = str(row.get("how") or "")
        if "STOCK-TIED" in how.upper() or "STOCK_TIED" in how.upper():
            return "unk"
        prev = row.get("prev")
        if prev is None and row.get("symbol") is not None:
            prev = self.prev_opt_price(row["symbol"], int(row["ns"]), float(row["price"]))
            row["prev"] = prev
        if option_aggressor is None:
            if bid is None or ask is None or q_ns is None:
                return "unk"
            side = sides.direction(row["right"], row["price"], row["ns"], [bid, ask, q_ns])
            return side if side != "unk" else "unk"
        got = option_aggressor({
            "price": row.get("price"),
            "bid": bid,
            "ask": ask,
            "prev": prev,
            "ns": row.get("ns"),
            "quote_ts": q_ns,
        })
        if got.get("label") in ("Tick+", "Tick-"):
            row["tick_note"] = got.get("label")
        aggressor = got.get("aggressor")
        right = str(row.get("right") or "").upper()
        if aggressor == "buy":
            return "bull" if right == "C" else "bear"
        if aggressor == "sell":
            return "bear" if right == "C" else "bull"
        if got.get("label") == "Mid":
            return "mid"
        return "unk"

    def reclassify_single_leg_order(self, order: dict | None) -> dict | None:
        """Keep /data side and OCIM badge aligned with Lee-Ready + tick after prev is attached."""
        if not order or order.get("multi") or len(order.get("legs") or []) != 1:
            return order
        leg = order["legs"][0]
        quotes = (order.get("quotes") or {}).get(leg.get("symbol")) or [leg.get("bid"), leg.get("ask"), None]
        source = (order.get("leg_quote_sources") or {}).get(leg.get("symbol")) or order.get("quote_source")
        row = {
            "symbol": leg.get("symbol"),
            "right": leg.get("right"),
            "price": cn.price(leg) if hasattr(cn, "price") else leg.get("price"),
            "ns": order.get("ns"),
            "q": quotes,
            "prev": leg.get("prev"),
            "multi": False,
            "side": order.get("side"),
            "how": order.get("how") or leg.get("how") or "",
            "quote_source": source,
        }
        side = self.classify_single_leg(row)
        stock_tied = "STOCK-TIED" in str(row.get("how") or "").upper()
        if stock_tied:
            side = "unk"
        order["side"] = side
        if row.get("tick_note"):
            order["tick_note"] = row.get("tick_note")
        if side in ("bull", "bear"):
            quotes = row.get("q") or quotes
            bid, ask, q_ns = _quote_tuple(quotes)
            if not nbbo.quote_valid_for_direction(bid, ask, q_ns, order.get("ns")):
                side = "unk"
                order["side"] = "unk"
            else:
                order["quotes"] = dict(order.get("quotes") or {})
                order["quotes"][leg.get("symbol")] = [bid, ask, q_ns]
                order["bid"], order["ask"], order["quote_ts"] = bid, ask, q_ns
        if side in ("bull", "bear"):
            order["ocim_direction"] = "BULL" if side == "bull" else "BEAR"
            order["lean"] = "Bullish" if side == "bull" else "Bearish"
            order["ocim_tier"] = order.get("ocim_tier") if order.get("ocim_tier") not in (None, "", "U") else "D"
        elif side == "mid":
            order["ocim_direction"] = "UNKNOWN"
            order["lean"] = "Unclear"
        else:
            order["ocim_direction"] = "UNKNOWN"
            if order.get("lean") not in ("Neutral", "Long vol", "Short vol", "Pin at middle", "Away from middle"):
                order["lean"] = "Unclear"
        return order

    def judge(self, row: dict) -> None:
        """定方向，记下用的买卖价和报价时间 q[2]（ns）；GitHub 录到的优先，其次窗口自己记的。判不出就保持原样。"""
        q = self.quote(row["symbol"], row["ns"], row["price"], row["size"])
        fb = self.rest_fallback_quotes.get(nbbo.trade_key(row["symbol"], row["ns"], row["price"], row["size"]))
        if not q and row.get("q") and row["q"][0] is not None and row["q"][1] is not None:
            q_ns = row["q"][2] if len(row["q"]) > 2 else None
            if q_ns is not None and int(q_ns) <= int(row["ns"]):
                q = row["q"]
        if q:
            bid, ask, q_ns = _quote_tuple(q)
            fallback = (
                row.get("quote_source") in {REST_SNAPSHOT_SOURCE, REST_SNAPSHOT_SOURCE_LEGACY, "massive_rest", "alpaca_latest", "rest_backfill", "rest"}
                or rest_snapshot_quote_ready(row)
                or (fb is not None and q_ns is not None and int(fb.get("quote_ts") or 0) == int(q_ns))
            )
            rest_ok = fallback and rest_snapshot_quote_ready({**row, "q": [bid, ask, q_ns], "quote_source": row.get("quote_source") or (fb or {}).get("quote_source")})
            if bid is None or ask is None or q_ns is None or q_ns > int(row["ns"]) or (
                not rest_ok and not nbbo.quote_valid_for_direction(bid, ask, q_ns, row["ns"])
            ):
                q = None
            else:
                row["q"] = [bid, ask, q_ns]
                if fallback:
                    labeled = (fb or {}).get("quote_source") or row.get("quote_source") or REST_SNAPSHOT_SOURCE
                    row["quote_source"] = labeled
                    if fb:
                        self._copy_rest_snapshot_fields(row, fb)
                sizes = self.quote_sizes.get(row["symbol"])
                if sizes:
                    row["bid_size"], row["ask_size"] = sizes
        if not row.get("multi"):
            classified = self.classify_single_leg(row)
            stock_tied = "STOCK-TIED" in str(row.get("how") or "").upper()
            if stock_tied:
                row["side"] = "unk"
            else:
                row["side"] = classified
            return
        if q:
            packed = row["q"]
            side = sides.direction(row["right"], row["price"], row["ns"], packed)
            if side != "unk":
                row["side"] = side

    def _record_side(self, symbol, trade, ns, bid, ask, q_ns, usable: bool) -> str:
        """Single-leg side at record time. Unknown stays unk (UI ?)."""
        if not usable or not nbbo.quote_valid_for_direction(bid, ask, q_ns, ns):
            return "unk"
        matched = of.OCC.match(str(symbol or ""))
        right = matched[3] if matched else ""
        try:
            price = float(trade.get("price"))
        except (TypeError, ValueError):
            return "unk"
        row = {
            "symbol": symbol, "ns": int(ns), "price": price, "right": right,
            "q": [bid, ask, q_ns], "how": "", "side": "unk",
            "quote_source": "ws" if usable else "none",
        }
        return self.classify_single_leg(row) or "unk"

    def note_quote_watch(self, symbol: str, seen_ns: int | None = None) -> None:
        if not symbol:
            return
        self.quote_watch.add(str(symbol))
        self.quote_watch_seen[str(symbol)] = int(seen_ns or self.market_ns or time.time_ns())
        from quant_lab.live_quote_engine import QUOTE_WATCH_MAX
        if len(self.quote_watch) > QUOTE_WATCH_MAX:
            self.expire_quote_watch()

    def expire_quote_watch(self, now_ns: int | None = None) -> None:
        """Drop idle watched contracts and enforce a hard cap. Day reset still clears the set."""
        from quant_lab.live_quote_engine import QUOTE_WATCH_IDLE_NS, QUOTE_WATCH_MAX
        now = int(now_ns or self.market_ns or time.time_ns())
        for sym in self.quote_watch:
            self.quote_watch_seen.setdefault(sym, now)
        stale = [
            sym for sym in list(self.quote_watch)
            if now - int(self.quote_watch_seen.get(sym) or 0) > QUOTE_WATCH_IDLE_NS
        ]
        for sym in stale:
            self.quote_watch.discard(sym)
            self.quote_watch_seen.pop(sym, None)
        if len(self.quote_watch) <= QUOTE_WATCH_MAX:
            return
        ranked = sorted(self.quote_watch, key=lambda s: int(self.quote_watch_seen.get(s) or 0))
        for sym in ranked[: len(self.quote_watch) - QUOTE_WATCH_MAX]:
            self.quote_watch.discard(sym)
            self.quote_watch_seen.pop(sym, None)

    def lookup_causal_quote(self, contract: str, trade_ts: int, max_age_ms: float | None = PRIOR_QUOTE_MAX_MS) -> list | None:
        """Latest window quote with quote_ts <= trade_ts. Newer post-trade quotes stay in the buffer unused."""
        with self._quotes_lock:
            history = list(self.quotes.get(contract, ()))
        return nbbo.lookup_causal_quote(history, int(trade_ts), max_age_ms=max_age_ms)

    def capture_trade_causal_quote(
        self,
        symbol: str,
        ns: int,
        price: float,
        size: float,
        *,
        attached: dict | None = None,
    ) -> dict | None:
        """Snapshot the last quote with ts <= trade_ts at trade receipt, not later processing.

        The live ring keeps about 2s of quotes per contract, indexed by quote_ts.
        This bounded per-trade record keeps bid/ask/quote_ts/age_ms so a print
        processed after that window can still use the quote from trade time.
        """
        if not symbol or ns is None or price is None or size is None:
            return None
        try:
            key = nbbo.trade_key(symbol, int(ns), float(price), float(size))
        except (TypeError, ValueError):
            return None
        existing = self.trade_causal_quotes.get(key)
        if existing and existing.get("quote_ts") is not None:
            self.trade_causal_quotes.move_to_end(key)
            return existing
        bid = ask = q_ns = None
        recv = None
        if isinstance(attached, dict):
            bid, ask, q_ns = attached.get("bid"), attached.get("ask"), attached.get("quote_ts")
            recv = attached.get("quote_received_at")
        if bid is None or ask is None or q_ns is None:
            prior = self.lookup_causal_quote(symbol, int(ns), max_age_ms=None)
            if prior:
                bid, ask, q_ns = prior[0], prior[1], prior[2]
                recv = self.lookup_causal_quote_recv(symbol, int(ns), max_age_ms=None)
        if bid is None or ask is None or q_ns is None:
            return None
        try:
            bid_f, ask_f, q_i, t_i = float(bid), float(ask), int(q_ns), int(ns)
        except (TypeError, ValueError):
            return None
        if q_i > t_i:
            return None
        age_ms = (t_i - q_i) / 1_000_000.0
        rec = {
            "bid": bid_f,
            "ask": ask_f,
            "quote_ts": q_i,
            "age_ms": age_ms,
            "quote_received_at": None if recv is None else int(recv),
        }
        self.trade_causal_quotes[key] = rec
        self.trade_causal_quotes.move_to_end(key)
        while len(self.trade_causal_quotes) > nbbo.TRADE_CAUSAL_QUOTE_MAX:
            self.trade_causal_quotes.popitem(last=False)
        return rec

    def captured_trade_quote(self, symbol: str, ns: int, price: float, size: float) -> list | None:
        try:
            key = nbbo.trade_key(symbol, int(ns), float(price), float(size))
        except (TypeError, ValueError):
            return None
        rec = self.trade_causal_quotes.get(key)
        if not rec:
            return None
        if not nbbo.quote_valid_for_direction(rec.get("bid"), rec.get("ask"), rec.get("quote_ts"), ns):
            return None
        return [float(rec["bid"]), float(rec["ask"]), int(rec["quote_ts"])]

    def lookup_causal_quote_recv(self, contract: str, trade_ts: int, max_age_ms: float | None = PRIOR_QUOTE_MAX_MS) -> int | None:
        """Local receive timestamp of the causal window quote, if the ring stored one."""
        with self._quotes_lock:
            history = list(self.quotes.get(contract, ()))
        _quote, recv = nbbo.lookup_causal_quote_with_recv(history, int(trade_ts), max_age_ms=max_age_ms)
        return recv

    def quote(self, symbol: str, ns: int, price: float, size: float) -> list | None:
        """Causal NBBO: recorded or window quote only if quote time <= trade time.

        After-trade fallback is a lookahead leak and is not used. Missing a
        pre-trade quote returns None so direction stays unknown.
        Kept local so the Windows window file list does not need the research package.
        """
        recorded = self.recorded.get(sides.key(symbol, ns, price, size))
        if recorded:
            bid, ask, rec_ns = _quote_tuple(recorded)
            if nbbo.quote_valid_for_direction(bid, ask, rec_ns, ns):
                return [bid, ask, rec_ns]
        captured = self.captured_trade_quote(symbol, ns, price, size)
        if captured:
            return captured
        prior = self.lookup_causal_quote(symbol, ns, PRIOR_QUOTE_MAX_MS)
        if prior:
            return prior
        saved = self.persisted_nbbo.get(nbbo.trade_key(symbol, ns, price, size))
        if saved:
            bid, ask, q_ns = saved.get("bid"), saved.get("ask"), saved.get("quote_ts")
            if nbbo.quote_valid_for_direction(bid, ask, q_ns, ns):
                if saved.get("bid_size") is not None or saved.get("ask_size") is not None:
                    self.quote_sizes[symbol] = (saved.get("bid_size"), saved.get("ask_size"))
                return [float(bid), float(ask), int(q_ns)]
        ocim = self.lookup_ocim01_quote(symbol, ns, price, size)
        if ocim and nbbo.quote_valid_for_direction(ocim.get("bid"), ocim.get("ask"), ocim.get("quote_ts"), ns):
            return [float(ocim["bid"]), float(ocim["ask"]), int(ocim["quote_ts"])]
        fb = self.rest_fallback_quotes.get(nbbo.trade_key(symbol, ns, price, size))
        if fb and fb.get("bid") is not None and fb.get("ask") is not None and fb.get("quote_ts") is not None:
            if nbbo.quote_valid_for_direction(fb.get("bid"), fb.get("ask"), fb.get("quote_ts"), ns):
                return [float(fb["bid"]), float(fb["ask"]), int(fb["quote_ts"])]
        return None

    def enable_rest_snapshot_fallback(self, cache: RestSnapshotCache | None = None) -> None:
        """SQRC看盘 live path: on-demand OPRA REST snapshots for unsubscribed / far-dated contracts."""
        if cache is not None:
            self.rest_snapshots = cache
        self._allow_rest_snapshot = True

    def _rest_snapshot_allowed(self) -> bool:
        return bool(self._allow_rest_snapshot) and not self.replay_history and bool(self.option_live())

    def _trade_is_live_fresh(self, ns, now_ns: int | None = None) -> bool:
        if ns is None or not self._rest_snapshot_allowed():
            return False
        now_ns = int(now_ns if now_ns is not None else time.time_ns())
        age_s = (now_ns - int(ns)) / 1_000_000_000.0
        return -2.0 <= age_s <= REST_SNAPSHOT_MAX_AGE_S

    def _rest_snapshot_trade_key(self, symbol, ns, price, size) -> tuple:
        return (symbol, int(ns or 0), float(price or 0), int(size or 0))

    def _is_restart_backfill_trade(self, symbol, ns, price, size) -> bool:
        return self._rest_snapshot_trade_key(symbol, ns, price, size) in self._ocim01_restored_keys

    def _row_missing_quote(self, row: dict) -> bool:
        bid, ask, _q_ns = _quote_tuple(row.get("q"))
        return bid is None or ask is None or bid < 0 or ask <= 0 or ask <= bid

    def _row_missing_greeks(self, row: dict) -> bool:
        return row.get("iv") is None or row.get("delta") is None

    def _row_needs_rest_snapshot(self, row: dict) -> bool:
        return self._row_missing_quote(row) or self._row_missing_greeks(row)

    def _copy_rest_snapshot_fields(self, row: dict, snap: dict) -> None:
        for key in ("iv", "implied_volatility", "delta", "gamma", "theta", "vega", "rho", "greeks", "underlying_price"):
            if snap.get(key) is not None:
                row[key] = snap.get(key)
        if snap.get("quote_ts") is not None and row.get("ns") is not None:
            row["quote_lag_ms"] = _lag_ms(row.get("ns"), snap.get("quote_ts"))
            row["quote_time"] = stamp(int(snap["quote_ts"]))

    def fill_rest_snapshot_fallback(self, rows: list[dict] | None = None) -> int:
        """Batch-fetch OPRA REST snapshots for live prints missing bid/ask or IV/Greeks.

        Never runs for history replay, restart backfill, or trades older than 120s.
        """
        if not self._rest_snapshot_allowed():
            return 0
        todo = []
        seen = set()
        for row in list(rows if rows is not None else self.options.all()):
            if not isinstance(row, dict) or not row.get("symbol"):
                continue
            if not self._trade_is_live_fresh(row.get("ns")):
                continue
            if self._is_restart_backfill_trade(row.get("symbol"), row.get("ns"), row.get("price"), row.get("size")):
                continue
            if self._row_needs_rest_snapshot(row):
                todo.append(row)
                seen.add(self._rest_snapshot_trade_key(row.get("symbol"), row.get("ns"), row.get("price"), row.get("size")))
        if self.ocim01 is not None:
            for rec in self._ocim_need_rest_records():
                symbol, ns, price, size = rec.get("symbol"), rec.get("execution_ts"), rec.get("price"), rec.get("size")
                if not symbol or ns is None or price is None or size is None:
                    continue
                key = self._rest_snapshot_trade_key(symbol, ns, price, size)
                if key in seen or not self._trade_is_live_fresh(ns) or self._is_restart_backfill_trade(symbol, ns, price, size):
                    continue
                missing_quote = rec.get("bid") is None or rec.get("ask") is None
                missing_greeks = rec.get("iv") is None or rec.get("delta") is None
                if not (missing_quote or missing_greeks):
                    continue
                todo.append({
                    "symbol": symbol, "ns": int(ns), "price": float(price), "size": int(size),
                    "q": [rec.get("bid"), rec.get("ask"), rec.get("quote_ts")],
                    "iv": rec.get("iv"), "delta": rec.get("delta"),
                    "quote_source": rec.get("quote_source"),
                    "_ocim_only": True,
                })
                seen.add(key)
        if not todo:
            return 0
        symbols = list(dict.fromkeys(r["symbol"] for r in todo))
        try:
            snaps = self.rest_snapshots.get_many(symbols)
        except Exception:
            snaps = {}
        filled = 0
        display_rows = {(r.get("symbol"), int(r.get("ns") or 0), float(r.get("price") or 0), int(r.get("size") or 0)): r
                        for r in self.options.all()}
        for row in todo:
            snap = snaps.get(row["symbol"])
            if not snap:
                continue
            live_row = display_rows.get((row.get("symbol"), int(row.get("ns") or 0), float(row.get("price") or 0), int(row.get("size") or 0)), row)
            if self._apply_rest_snapshot(live_row, snap):
                if not live_row.get("_ocim_only"):
                    self.judge(live_row)
                filled += 1
                row.update({k: live_row.get(k) for k in (
                    "q", "quote_source", "iv", "delta", "gamma", "theta", "vega", "rho",
                    "greeks", "quote_lag_ms", "quote_time", "side",
                )})
        if filled:
            self._quote_gen += 1
            self.options.changed += 1
            self._overlay_ocim01_rest_fallback(todo)
        return filled

    def _apply_rest_snapshot(self, row: dict, snap: dict) -> bool:
        applied = False
        snap_causal = False
        if snap.get("quote_ts") is not None and row.get("ns") is not None:
            snap_causal = int(snap["quote_ts"]) <= int(row["ns"]) and (
                (int(row["ns"]) - int(snap["quote_ts"])) / 1_000_000.0 <= PRIOR_QUOTE_MAX_MS
            )
        if (
            self._row_missing_quote(row)
            and snap.get("bid") is not None
            and snap.get("ask") is not None
            and snap.get("quote_ts") is not None
            and snap_causal
        ):
            row["q"] = [float(snap["bid"]), float(snap["ask"]), int(snap["quote_ts"])]
            row["quote_source"] = REST_SNAPSHOT_SOURCE
            row["quote_age_ms"] = (int(row["ns"]) - int(snap["quote_ts"])) / 1_000_000.0
            if snap.get("bid_size") is not None:
                row["bid_size"] = snap.get("bid_size")
            if snap.get("ask_size") is not None:
                row["ask_size"] = snap.get("ask_size")
            key = nbbo.trade_key(row["symbol"], row["ns"], row["price"], row["size"])
            self.rest_fallback_quotes[key] = dict(snap)
            applied = True
        if snap.get("iv") is not None or snap.get("delta") is not None or isinstance(snap.get("greeks"), dict):
            self._copy_rest_snapshot_fields(row, snap)
            if row.get("quote_source") is None and not self._row_missing_quote(row):
                # Keep the causal quote source; still record that Greeks came from the live snapshot.
                row["greeks_source"] = REST_SNAPSHOT_SOURCE
            elif self._row_missing_quote(row) is False and row.get("quote_source") != REST_SNAPSHOT_SOURCE:
                row.setdefault("greeks_source", REST_SNAPSHOT_SOURCE)
            applied = True
        if applied and row.get("quote_source") == REST_SNAPSHOT_SOURCE:
            key = nbbo.trade_key(row["symbol"], row["ns"], row["price"], row["size"])
            stored = dict(self.rest_fallback_quotes.get(key) or snap)
            stored.update({k: row.get(k) for k in ("iv", "delta", "gamma", "theta", "vega", "rho", "greeks") if row.get(k) is not None})
            self.rest_fallback_quotes[key] = stored
        elif snap.get("quote_ts") is not None and row.get("ns") is not None and int(snap["quote_ts"]) > int(row["ns"]):
            row["post_trade_quote"] = {
                "bid": snap.get("bid"), "ask": snap.get("ask"), "quote_ts": snap.get("quote_ts"),
            }
        return applied

    def _overlay_ocim01_rest_fallback(self, rows: list[dict], records: list[dict] | None = None) -> int:
        """Write live REST snapshot bid/ask/Greeks onto the in-memory OCIM-01 records.

        ``records`` limits the work to those OCIM-01 records; default is every live one.
        """
        if self.ocim01 is None:
            return 0
        by_key = {}
        for row in rows or ():
            if not row.get("symbol") or row.get("ns") is None:
                continue
            by_key[(row["symbol"], int(row["ns"]), float(row["price"]), int(row["size"]))] = row
        n = 0
        if not by_key:
            return 0
        live_recs = self._ocim_records_for_keys(by_key) if records is None else list(records)
        for rec in live_recs:
            symbol, ns, price, size = rec.get("symbol"), rec.get("execution_ts"), rec.get("price"), rec.get("size")
            if not symbol or ns is None or price is None or size is None:
                continue
            row = by_key.get((symbol, int(ns), float(price), int(size)))
            if not row:
                continue
            if row.get("quote_source") != REST_SNAPSHOT_SOURCE and row.get("greeks_source") != REST_SNAPSHOT_SOURCE:
                continue
            bid, ask, q_ns = _quote_tuple(row.get("q"))
            if row.get("quote_source") == REST_SNAPSHOT_SOURCE and bid is not None and ask is not None:
                rec["bid"] = float(bid)
                rec["ask"] = float(ask)
                rec["quote_ts"] = None if q_ns is None else int(q_ns)
                rec["quote_time"] = stamp(int(q_ns)) if q_ns is not None else ""
                rec["quote_lag_ms"] = _lag_ms(int(ns), q_ns)
                rec["quote_source"] = REST_SNAPSHOT_SOURCE
                rec["bid_size"] = row.get("bid_size", rec.get("bid_size"))
                rec["ask_size"] = row.get("ask_size", rec.get("ask_size"))
            if row.get("iv") is not None:
                rec["iv"] = row.get("iv")
                rec["implied_volatility"] = row.get("iv")
            greeks = row.get("greeks") if isinstance(row.get("greeks"), dict) else {}
            for key in ("delta", "gamma", "theta", "vega", "rho"):
                val = row.get(key, greeks.get(key))
                if val is not None:
                    rec[key] = val
            if greeks:
                rec["greeks"] = greeks
            if row.get("underlying_price") is not None:
                rec["underlying_price"] = row.get("underlying_price")
            rec["greeks_source"] = row.get("greeks_source") or row.get("quote_source") or REST_SNAPSHOT_SOURCE
            if hasattr(self.ocim01, "upsert"):
                stored = self.ocim01.upsert(rec)
                if hasattr(self.ocim01, "remember_large"):
                    self.ocim01.remember_large(stored)
                self._index_ocim01_quote_record(stored)
            n += 1
        if n:
            self._ocim01_dirty = True
        return n

    def apply_saved_rest_fallback_quotes(self) -> int:
        """After restart, restore already-saved REST fallback quotes from OCIM-01. Never calls REST."""
        if self.replay_history or self.ocim01 is None:
            return 0
        saved = {}
        rest_rows = self.ocim01.rest_fallback_records() if hasattr(self.ocim01, "rest_fallback_records") else self.ocim01.values()
        for rec in rest_rows:
            if rec.get("quote_source") not in {REST_SNAPSHOT_SOURCE, REST_SNAPSHOT_SOURCE_LEGACY}:
                continue
            symbol, ns, price, size = rec.get("symbol"), rec.get("execution_ts"), rec.get("price"), rec.get("size")
            if not symbol or ns is None or price is None or size is None:
                continue
            if rec.get("bid") is None or rec.get("ask") is None:
                continue
            saved[nbbo.trade_key(symbol, int(ns), float(price), float(size))] = rec
        restored = 0
        for row in self.options.all():
            key = nbbo.trade_key(row["symbol"], row["ns"], row["price"], row["size"])
            rec = saved.get(key)
            if not rec:
                continue
            q_ns = rec.get("quote_ts")
            row["q"] = [float(rec["bid"]), float(rec["ask"]), None if q_ns is None else int(q_ns)]
            row["quote_source"] = REST_SNAPSHOT_SOURCE
            snap = {
                "bid": rec.get("bid"), "ask": rec.get("ask"), "quote_ts": q_ns,
                "iv": rec.get("iv"), "implied_volatility": rec.get("implied_volatility", rec.get("iv")),
                "delta": rec.get("delta"), "gamma": rec.get("gamma"), "theta": rec.get("theta"),
                "vega": rec.get("vega"), "rho": rec.get("rho"), "greeks": rec.get("greeks"),
                "underlying_price": rec.get("underlying_price"),
            }
            self.rest_fallback_quotes[key] = snap
            self._copy_rest_snapshot_fields(row, snap)
            self.judge(row)
            restored += 1
        if restored:
            self.options.changed += 1
        return restored

    def option_trade(self, t: dict) -> tuple[tuple, dict] | None:
        """一笔原始成交 （≥20 万）→ 一行；deep = 深度价内。"""
        k, ns = of.parse(t["symbol"]), sides.trade_ns(t["time"])
        matched = of.OCC.match(t["symbol"])
        ticker = self.snapshot_names()[2].get(matched[1]) if matched else None
        if not ticker:
            return None
        if t["premium"] < of.BIG:
            return None
        at = pd.Timestamp(t["time"]).tz_convert(ad.NY)
        proxy, _ = lm.INDEX_PROXY.get(ticker, (ticker, 1.0))
        path, deep = self.paths.get(proxy, pd.Series(dtype=float)), False
        if len(path) and (ticker not in lm.INDEX_PROXY or ticker in self.ratio):
            here = lm.spot_at(path, at, float(path.iloc[-1])) * self.ratio.get(ticker, 1.0)
            deep = (1 - k["strike"] / here if k["right"] == "C" else k["strike"] / here - 1) > lm.OPT_ITM
        codes_raw = t.get("codes", "")
        codes_str = ",".join(str(c) for c in codes_raw) if isinstance(codes_raw, (list, tuple, set)) else str(codes_raw or "")
        # 实时推送和事后回补都按交易所的成交代码认多腿；只信调用方的标记，实时组合会全被当成单腿
        letters = of._codes_set(codes_str)
        if letters & self.void:
            return None
        multi = bool(t.get("multi")) or bool(letters & self.multi)
        row = {
            "ns": ns, "time": at.strftime("%H:%M:%S"), "ticker": ticker, "right": k["right"], "strike": k["strike"], "exp": k["expiration"],
            "price": t["price"], "size": t["size"], "money": t["premium"], "multi": multi, "symbol": t["symbol"],
            "side": "unk", "q": [None, None, None], "deep": deep, "codes": codes_str,
            "how": t.get("how") or cn.how(" ".join(self.how.get(c, "") for c in t.get("codes", ""))),
            "ultra": ultra("option", ticker, t["premium"]),
            "exchange": t.get("exchange") or t.get("x") or "",
            "trade_id": tape_trade_id(t.get("trade_id") or t.get("i"))}
        self.capture_trade_causal_quote(t["symbol"], ns, float(t["price"]), float(t["size"]))
        self.hydrate_row_from_ocim01(row)
        self.judge(row)
        # Any live big-order contract stays on the quote watch, including LEAPS
        # and strikes outside the ±15% prewarm band. Watch is for the NEXT print;
        # this print still needs a quote that already existed at trade time.
        self.note_quote_watch(t["symbol"], ns)
        self.quote_lru.touch(t["symbol"], ns, traded=True)
        self._note_opt_print(t["symbol"], ns, float(t["price"]))
        return option_print_key(t["symbol"], ns, t["price"], t["size"], row["exchange"], row["trade_id"]), row

    def fetch_options(self, symbols: list[str], start: pd.Timestamp, live: bool) -> None:
        end = min(pd.Timestamp.now(tz=ad.NY) + pd.Timedelta(seconds=30), self.opt_bounds[1] + of.LATE)
        if start >= end:
            return
        raw_trades = of.big_trades(symbols, (start, end - of.LATE), self.multi, self.void, lm.session())
        self.health.note_messages(STREAM_OPRA_TRADES, len(raw_trades))
        found = dedupe_found([r for t in raw_trades if (r := self.option_trade(t))])
        # REST backfill must reuse locally recorded OCIM-01 bid/ask before any
        # new sidecar row is written. Never replace CAUSAL_OK with a live snapshot.
        self.hydrate_ocim01_quotes([item[1] for item in found])
        self.record_ocim01_from_display(found)
        if found:
            self.adopt_live_option_session()
        fresh = self.options.add(found)
        self.apply_persisted_nbbo()
        self.hydrate_ocim01_quotes()
        # 冷门合约第一次出大单，之前没记过报价：马上取最新报价。报价时间早于成交，就是成交时有效的那个
        cold = [r for r in fresh if r["side"] == "unk" and time.time_ns() - r["ns"] < 60_000_000_000]
        if cold and self.option_live():
            names = list(dict.fromkeys(r["symbol"] for r in cold))
            for i in range(0, len(names), 100):
                self.snap(names[i:i + 100])
            for r in cold:
                self.judge(r)
            self.options.changed += 1
        self.fill_rest_snapshot_fallback(self.options.all())
        if live:
            self.lag.extend((time.time_ns() - r["ns"]) / 1e9 for r in fresh if r["money"] >= lm.option_large_order_threshold(r["ticker"]))

    def poll_options(self, ex, back: int) -> None:
        self.adopt_live_option_session()
        start = max(self.opt_bounds[0], pd.Timestamp.now(tz=ad.NY) - pd.Timedelta(seconds=back))
        ready = [c for c in self.premium if c in self.known]
        new = [c for c in self.premium if c not in self.known]
        list(ex.map(lambda x: self.fetch_options(x, start, True), [ready[i:i + 100] for i in range(0, len(ready), 100)]))

        def backfill(part):
            self.fetch_options(part, self.opt_bounds[0], False)
            self.known.update(dict.fromkeys(part, time.time()))
        list(ex.map(backfill, [new[i:i + 100] for i in range(0, len(new), 100)]))
        self.poll_ocim01_legs(ex, back)

    def _bump_order_rev(self, order_id: int) -> None:
        self._order_rev_seq += 1
        self._order_rev[order_id] = self._order_rev_seq

    def _insert_order_sorted(self, order: dict) -> None:
        key = (-int(order["ns"]), -int(order["id"]))
        orders = self.orders
        if not orders or key <= (-int(orders[0]["ns"]), -int(orders[0]["id"])):
            orders.insert(0, order)
            return
        lo, hi = 0, len(orders)
        while lo < hi:
            mid = (lo + hi) // 2
            m = orders[mid]
            if (-int(m["ns"]), -int(m["id"])) < key:
                lo = mid + 1
            else:
                hi = mid
        orders.insert(lo, order)

    def combine(self) -> None:
        """把成交合成一张张单子：组合按同一标的、同一毫秒合并。只重算有变化的。

        收数据循环、画面发布都会调用；同一时间只让一个线程做，否则后写的旧结果会盖掉刚加的新单。"""
        with self._combine_lock:
            began, before = time.time(), self.made
            self._combine_unlocked()
            if self.made is not before:
                self._combine_cost = time.time() - began

    def _pair_ids(self, rows: list[dict], spots: dict) -> list[tuple[int, ...]]:
        """配对结果只取每组的单号。先按股票、再按“隔开超过配对窗口”切成小段：
        不同段本来就不会配到一起，没变的段直接用上次的结果，只重算有新单的那一段。"""
        from quant_lab.ocim_v3.constants import PAIR_WINDOW_MS
        from quant_lab.ocim_v3.live import pair_rows
        gap = PAIR_WINDOW_MS * 1_000_000
        by_ticker: dict[str, list[dict]] = defaultdict(list)
        for r in rows:
            by_ticker[str(r.get("ticker") or "")].append(r)
        old, memo, out = self._pair_memo, {}, []
        for ticker, group in by_ticker.items():
            group.sort(key=lambda r: int(r.get("ns") or 0))
            start = 0
            for i in range(1, len(group) + 1):
                if i < len(group) and int(group[i].get("ns") or 0) - int(group[i - 1].get("ns") or 0) <= gap:
                    continue
                part = group[start:i]
                start = i
                # 配对只看合约、张数、时间和成交代码，不看报价
                key = tuple((r["id"], r.get("symbol"), r.get("exp"), r.get("strike"), r.get("right"),
                             r.get("size"), r.get("ns"), r.get("codes"), bool(r.get("multi"))) for r in part)
                got = old.get(key)
                if got is None:
                    got = [tuple(int(p.print_id) for p in g.prints) for g in pair_rows(part, spots)]
                memo[key] = got
                out.extend(got)
        self._pair_memo = memo
        return out

    def how_of(self, codes) -> str:
        """成交代码 → 怎么成交的。优先用官方文字说明；还没读到时用 OPRA 固定代码。"""
        out = []
        for c in sorted(of._codes_set(codes)):
            text = self.how.get(c) if self.how else None
            out.append(cn.how(text) if text else OPRA_HOW.get(c, ""))
        parts = list(dict.fromkeys(p for tag in out for p in tag.split(" | ") if p))
        return " | ".join(sorted(parts, key=lambda p: p != "STOCK-TIED"))

    def _combine_unlocked(self) -> None:
        unk_quote_gen = int(getattr(self, "_unk_quote_gen", 0))
        made_changed = self.made[0] if self.made else -1
        made_at = self.made[1] if self.made and len(self.made) > 1 else 0.0
        made_unk_quotes = self.made[2] if self.made and len(self.made) > 2 else -1
        options_dirty = made_changed != self.options.changed
        unk_dirty = made_unk_quotes != unk_quote_gen
        if not options_dirty and not unk_dirty:
            return
        # 上次算了多久，就至少歇两倍时间（最多 2 秒），开盘收盘单子再密也给收单留出空档
        min_gap = max(0.05 if options_dirty else 1.0, min(2.0, 2.0 * self._combine_cost))
        if made_at > 0.0 and time.time() - made_at < min_gap:
            return
        self.made = (self.options.changed, time.time(), unk_quote_gen)
        rows = self.options.all()
        for r in rows:  # 重启后补回来的行只有代码，没有“场内 / 对敲”的文字；两条路要认出同样的东西
            if not r.get("how") and r.get("codes"):
                r["how"] = self.how_of(r["codes"])
        packages = pkg.infer_packages(rows)
        packed_ids = {r["id"] for part in packages for r in part}

        # Incremental single-leg fast-path: O(new_rows) instead of O(all_3000+_rows)!
        if (
            made_changed != -1
            and options_dirty
            and not unk_dirty
            and self._combined_row_ids
            and len(rows) > len(self._combined_row_ids)
        ):
            new_rows = [r for r in rows if r["id"] not in self._combined_row_ids]
            if (
                new_rows
                and len(new_rows) == len(rows) - len(self._combined_row_ids)
                and all(not r.get("multi") and r["id"] not in packed_ids for r in new_rows)
                and not self.ocim01_companion_rows(new_rows)
            ):
                touched_syms: set[str] = set()
                for r in new_rows:
                    if (not causal_quote_ready(r.get("q"), r.get("ns")) and not rest_snapshot_quote_ready(r)) or r.get("side") in (None, "", "unk"):
                        self.judge(r)
                        if (not causal_quote_ready(r.get("q"), r.get("ns")) and not rest_snapshot_quote_ready(r)) or r.get("side") in (None, "", "unk"):
                            sym_u = r.get("symbol")
                            if sym_u:
                                self._unk_symbols.add(sym_u)
                    self._combined_row_ids.add(r["id"])
                    mark = ((r["id"], r["side"], r["deep"], r["q"][0], r["q"][2] if len(r["q"]) > 2 else None),)
                    order = self.lean(make_order([r], trade_date=self.opt_day))
                    self.cache[(r["id"],)] = (mark, order)
                    if order:
                        self.attach_opt_prev(order)
                        self.reclassify_single_leg_order(order)
                        self.tickets[order["id"]] = order
                        self._insert_order_sorted(order)
                        self._bump_order_rev(order["id"])
                        for leg in order.get("legs") or ():
                            s = leg.get("symbol")
                            if s:
                                self._orders_by_sym[s].append(order)
                                touched_syms.add(s)
                for sym in touched_syms:
                    grp = self._orders_by_sym.get(sym) or []
                    if not grp:
                        continue
                    prev_sigs = {o["id"]: (o.get("repeat"), o.get("repeat_count"), o.get("repeat_label"), o.get("repeat_trend")) for o in grp}
                    for o in grp:
                        o.pop("repeat", None)
                    cn.mark_repeats(grp)
                    mark_repeat_flow(grp)
                    for o in grp:
                        cur_sig = (o.get("repeat"), o.get("repeat_count"), o.get("repeat_label"), o.get("repeat_trend"))
                        if cur_sig != prev_sigs.get(o["id"]):
                            self._bump_order_rev(o["id"])
                self._option_total_cache = None
                self._nbbo_dirty = True
                self._ocim01_dirty = True
                return

        groups: dict[tuple, list[dict]] = defaultdict(list)
        refreshed = False
        unk_syms: set[str] = set()
        for r in rows:
            if (not causal_quote_ready(r.get("q"), r.get("ns")) and not rest_snapshot_quote_ready(r)) or r.get("side") in (None, "", "unk"):
                before = (tuple(r.get("q") or ()), r.get("side"))
                self.judge(r)
                if (tuple(r.get("q") or ()), r.get("side")) != before:
                    refreshed = True
                if (not causal_quote_ready(r.get("q"), r.get("ns")) and not rest_snapshot_quote_ready(r)) or r.get("side") in (None, "", "unk"):
                    sym = r.get("symbol")
                    if sym:
                        unk_syms.add(sym)
        self._unk_symbols = unk_syms
        companions = self.ocim01_companion_rows(rows)
        for r in companions:
            if not causal_quote_ready(r.get("q"), r.get("ns")) and not rest_snapshot_quote_ready(r):
                self.judge(r)
        if refreshed:
            self.options.changed += 1
        if HAS_OCIM_V3 and classify_rows:
            pair_src = [r for r in rows if r.get("multi")] + companions
            by_id = {r["id"]: r for r in rows}
            by_id.update({r["id"]: r for r in companions})
            multi_rows = [r for r in rows if r.get("multi")]
            single_rows = [r for r in rows if not r.get("multi")]
            spots = {t: self.latest_spot(t) for t in {r["ticker"] for r in pair_src}}
            try:
                paired = self._pair_ids(pair_src, spots) if pair_src else []
            except Exception:
                paired = []
            used_display = set()
            if paired:
                for ids in paired:
                    legs = [by_id[i] for i in ids if i in by_id]
                    display_legs = [x for x in legs if not x.get("_companion")]
                    if display_legs:
                        # 不用配对的流水号做钥匙：前面多一组，后面全部移位，算好的单子会整份作废重算
                        groups[("v3", tuple(sorted(x["id"] for x in legs)))] = legs
                        used_display.update(x["id"] for x in display_legs)
                for r in multi_rows:
                    if r["id"] not in used_display:
                        groups[(r["ticker"], r["ns"] // 1_000_000, r["id"])].append(r)
            else:
                for r in multi_rows:
                    groups[(r["ticker"], r["ns"] // 1_000_000)].append(r)
            for r in single_rows:
                groups[(r["id"],)].append(r)
        else:
            for r in rows:
                groups[(r["ticker"], r["ns"] // 1_000_000) if r["multi"] else (r["id"],)].append(r)
        if packages:
            for r_id in packed_ids:
                groups.pop((r_id,), None)
            for part in packages:
                groups[("v3", "pkg", tuple(sorted(r["id"] for r in part)))] = pkg.package_legs(part)
        cache, out = {}, []
        for k, legs in groups.items():
            mark = tuple((x["id"], x["side"], x["deep"], x["q"][0], x["q"][2] if len(x["q"]) > 2 else None) for x in legs)
            if k[0] == "v3":  # 组合的判断还看这些，任何一项变了都要重算
                mark += tuple((x["q"][1] if len(x["q"]) > 1 else None, x.get("iv"), x.get("delta"), x.get("greeks_asof_ns"), x.get("spot"), x.get("prev")) for x in legs)
            old = self.cache.get(k)
            if old and old[0] == mark:
                cache[k] = old
                order = old[1]
                if order:
                    if order.get("side") in (None, "", "unk", "mid"):
                        self.attach_opt_prev(order)
                        self.reclassify_single_leg_order(order)
                        self._bump_order_rev(order["id"])
                    out.append(order)
            else:
                order = self.lean(make_order(legs, trade_date=self.opt_day))
                cache[k] = (mark, order)
                if order:
                    self.attach_opt_prev(order)
                    self.reclassify_single_leg_order(order)
                    self._bump_order_rev(order["id"])
                    out.append(order)
        for o in out:
            o.pop("repeat", None)
        cn.mark_repeats(out)
        mark_repeat_flow(out)
        self.cache, self.orders, self.tickets = cache, sorted(out, key=lambda o: (-o["ns"], -o["id"])), {o["id"]: o for o in out}
        self._combined_row_ids = {r["id"] for r in rows}
        by_sym: dict[str, list[dict]] = defaultdict(list)
        for o in self.orders:
            if o["id"] not in self._order_rev:
                self._bump_order_rev(o["id"])
            for leg in o.get("legs") or ():
                s = leg.get("symbol")
                if s:
                    by_sym[s].append(o)
        self._orders_by_sym = by_sym
        self._option_total_cache = None
        self._nbbo_dirty = True
        self._ocim01_dirty = True

    def latest_spot(self, ticker: str) -> float | None:
        """标的最近的现价（指数用 ETF 换算）；没有就返回 None。"""
        try:
            proxy, _ = lm.INDEX_PROXY.get(ticker, (ticker, 1.0))
            path = self.paths.get(proxy)
            if path is not None and len(path) and (ticker not in lm.INDEX_PROXY or ticker in self.ratio):
                return float(path.iloc[-1]) * self.ratio.get(ticker, 1.0)
        except Exception:  # noqa: BLE001
            pass
        return None

    def gex_walls(self) -> dict:
        """期权墙：每 5 分钟重读一次仓库里的免费数据文件；读不到就返回空。"""
        if time.time() - getattr(self, "_gex_at", 0.0) > 300 or not hasattr(self, "_gex"):
            try:
                self._gex = load_gex_walls(Path(__file__).resolve().parents[1])
            except Exception:  # noqa: BLE001
                self._gex = {}
            self._gex_at = time.time()
        return self._gex

    def context(self, o: dict) -> tuple:
        """这张单当时的现价、日期和每条腿的资料。"""
        proxy, _ = lm.INDEX_PROXY.get(o["ticker"], (o["ticker"], 1.0))
        path, spot = self.paths.get(proxy), None
        if path is not None and len(path) and (o["ticker"] not in lm.INDEX_PROXY or o["ticker"] in self.ratio):
            spot = lm.spot_at(path, pd.Timestamp(o["ns"], tz="UTC").tz_convert(ad.NY), float(path.iloc[-1])) * self.ratio.get(o["ticker"], 1.0)
        info = {x["symbol"]: {"bid": o["quotes"][x["symbol"]][0], "ask": o["quotes"][x["symbol"]][1], "volume": self.volume.get(x["symbol"]), "oi": self.oi.get(x["symbol"])} for x in o["legs"]}
        return spot, date.fromisoformat(self.opt_day), info

    def card(self, number: int) -> dict:
        """点开一张单显示的卡片（保留原模版，补齐置信度、原因与逐腿盘口/延迟/Vol-OI/条件码）。"""
        o = self.tickets.get(number)
        if not o:
            return {"error": "这张单已经更新，请再点一次。"}
        spot, today, _ = self.context(o)
        acts, single = known_acts(o), not o["multi"]
        badge = {"bull": "🟢 偏多", "bear": "🔴 偏空", "pin": "🟡 " + target(o) if o["side"] == "pin" else "", "mid": "⚪ 中间价，分不清"}.get(o["side"], "❓ 分不清")
        tip = "买卖按成交价推断；也可能是平仓或对冲"
        if "STOCK-TIED" in o["how"]:
            tip = "同时买卖股票的单，多半是对冲，方向不可靠"
        elif o["name"] == "Risk Reversal" and o["side"] == "bear":
            tip = "这种单多半是给手上股票买保险，不一定看跌"
        elif o["name"].startswith("Box") or o.get("ocim_structure") == "POTENTIAL_BOX":
            tip = "箱式是借钱或放贷，跟涨跌无关"
        elif "Roll" in o["name"] or "Calendar" in o["name"]:
            tip = "多半是移仓，把旧的换到新的到期日"
        elif o.get("tilt"):
            tip = "方向是估算：看股价上涨时整张单赚还是亏"
        elif o["multi"] and not acts:
            tip = "有的腿成交在中间价或缺报价，看不出是买还是卖，所以不画盈亏"
        legs = leg_details(o, spot, today, self.volume, self.oi, self.recorded_meta)
        card_legs = [{
            **l,
            "exp": l["exp_short"],
            "exp_iso": l["exp"],
        } for l in legs]
        card = {
            "ticker": o["ticker"], "name": o["name"], "name_en": o.get("ocim_structure") or o["name"],
            "word": "" if single else (NAMES.get(o["name"]) or NAMES.get(o.get("ocim_structure", ""), "")),
            "badge": badge, "side": o["side"],
            "confidence": o.get("confidence", "NONE"),
            "confidence_label": o.get("confidence_label", "无法判定"),
            "reason": o.get("reason", ""),
            "ocim_engine": o.get("ocim_engine", ""),
            "ocim_direction": o.get("ocim_direction", ""),
            "ocim_tier": o.get("ocim_tier", ""),
            "ocim_structure": o.get("ocim_structure", ""),
            "ocim_reason": o.get("ocim_reason", ""),
            "ocim_group_id": o.get("ocim_group_id", ""),
            "ocim_tag": o.get("ocim_tag", ""),
            "cond_tags": cond_tags_of(o.get("how", ""), bool(o.get("multi"))),
            "vol_gt_oi": any(l["vol_gt_oi"] for l in legs),
            "money": o["money"], "multi": o["multi"],
            "say": order_line(o, today), "spot": spot,
            "payoff": payoff(o, spot), "strikes": sorted({x["strike"] for x in o["legs"]}), "tip": tip,
            "foot": " · ".join(x for x in (o["time"], label(o["how"]) if o["how"] else "", label(o["repeat"]) if o.get("repeat") else "", f"各腿金额相加 {yuan(o['money'])}" if o["multi"] else f"金额 {yuan(o['money'])}") if x),
            "legs": card_legs,
            "full": self.ticket(number),
        }
        ok, tags = _assess_actionable(card | {"how": o.get("how", ""),
                                             "tag": " · ".join(label(x) for x in (o["how"], o.get("repeat")) if x)})
        rc = int(o.get("repeat_count") or 0)
        return card | {"actionable": ok, "actionable_tags": tags,
                       "repeat_count": rc if rc >= 2 else 0, "repeat_label": o.get("repeat_label", "") if rc >= 2 else "",
                       "repeat_trend": o.get("repeat_trend", "") if rc >= 2 else "", "is_box_spread": is_box_spread(card)} | order_opening_fields(legs)

    def lean(self, o: dict | None) -> dict | None:
        """名称判不出方向的组合，再看整张对股价涨跌的敏感度，并同步更新置信度与说明。"""
        if o and o.get("ocim_v3"):
            return o
        if o and o["multi"] and o["side"] in ("combo", "unk") and (got := cn.tilt(o, *self.context(o)[:2])):
            new_side = SIDES.get(got, "combo")
            reason = o.get("reason", "")
            if "跨期估算" not in reason:
                reason = " · ".join(x for x in (reason, "跨期估算") if x)
            o |= {"lean": got, "tilt": True, "side": new_side, "confidence": "LOW", "confidence_label": CONF_LABELS["LOW"], "reason": reason}
        return o

    def ticket(self, number: int) -> str:
        """点开一张单看到的完整内容。"""
        o = self.tickets.get(number)
        if not o:
            return "这张单已经更新，请再点一次。"
        extra = []
        if o.get("ocim_engine"):
            extra.append(f"引擎：{o['ocim_engine']}（结构：{o.get('ocim_structure') or o['name']}｜置信度：{o.get('confidence_label', '无法判定')}" + (f"｜说明：{o['reason']}" if o.get("reason") else "") + "）")
        if o.get("tilt"):
            extra.append("整张的方向是估算：看股价上涨时这张单赚还是亏。也可能是平仓或移仓。")
        return notes(cn.ticket(o, *self.context(o))) + ("\n" + "\n".join(extra) if extra else "")

    def line(self, o: dict) -> str:
        """列表里的一行重点。"""
        if "line" not in o:
            try:
                o["line"] = order_line(o, date.fromisoformat(self.opt_day))
            except Exception as exc:  # noqa: BLE001 - 一句说明写不出来，不能让整个画面停住
                self.note_bad_order(o, exc)
                o["line"] = "这张单说明写不出来"
        return o["line"]

    def note_bad_order(self, o: dict, exc: Exception) -> None:
        """记下处理不了的单子（只记类型和单号），给 /api/stream_health 和日志看。"""
        oid = o.get("id")
        if oid not in self.bad_orders:
            self.bad_orders[oid] = type(exc).__name__
            print(f"[看盘] 单子 {oid} 处理出错：{type(exc).__name__}: {str(exc)[:120]}", file=sys.stderr, flush=True)

    def dark_ticket(self, number: int) -> str:
        """点开一笔暗池：这笔的资料，加上同一价位今天累计多少。"""
        rows = self.dark.all()
        r = next((x for x in rows if x["id"] == number), None)
        if not r:
            return "这一笔已经更新，请再点一次。"
        mine = [x for x in rows if x["ticker"] == r["ticker"]]
        near = [x for x in mine if abs(x["price"] / r["price"] - 1) <= 0.001]
        total = lambda rows, side: sum(x["money"] for x in rows if x["side"] == side) / 1e6  # noqa: E731
        q, when = r.get("q") or (None, None), r["when"] or "盘中"
        lines = [f"{r['ticker']} 场外大单 ${r['money'] / 1e6:,.2f}M [{when}{' | 超大单' if r['ultra'] else ''}]", f"时间 {stamp(r['ns'])} ET", f"{r['size']:,.0f} 股 @{r['price']:,.4f}".rstrip("0").rstrip(".")]
        dl = dark_delay_fields(r)
        if dl["is_delayed"]:
            lines.append(f"⚠️ {dl['delay_label']}：这笔是晚一些才报出来的，成交时间比看到的时候早，别当成刚进场的新资金")
        if where := dark_spot(r):
            lines.append(f"当时买价 {q[0]:,.2f} / 卖价 {q[1]:,.2f}，成交{'在中间' if where == '中间' else where}")
        lines += [f"同一价位（{r['price'] * 0.999:,.2f}–{r['price'] * 1.001:,.2f}）今天 {len(near)} 笔 ${sum(x['money'] for x in near) / 1e6:,.1f}M：偏买 {total(near, 'bull'):,.1f}M / 偏卖 {total(near, 'bear'):,.1f}M",
                  f"{r['ticker']} 今天合计 {len(mine)} 笔 ${sum(x['money'] for x in mine) / 1e6:,.1f}M，这笔排第 {1 + sum(x['money'] > r['money'] for x in mine)}"]
        return "\n".join(lines + ["偏买偏卖是推断；收盘后按收盘价成交的，颜色不可靠。"])

    def snap(self, symbols: list[str]) -> None:
        from quant_lab.alpaca_rate_budget import acquire
        from quant_lab.alpaca_tier import note_http, option_feed
        acquire()
        r = lm.session().get(f"{of.BASE}/quotes/latest", params={"symbols": ",".join(symbols), "feed": option_feed()}, headers=ad._headers(), timeout=5)
        status = getattr(r, "status_code", 200)
        if status in {401, 403, 409, 422}:
            note_http(status, str(getattr(r, "text", "") or "")[:300])
        r.raise_for_status()
        got = {}
        sizes = {}
        for c, q in (r.json().get("quotes") or {}).items():
            bid, ask, q_ns = _quote_tuple(q if isinstance(q, dict) else q)
            if bid is None or ask is None or q_ns is None:
                continue
            try:
                got[c] = [float(bid), float(ask), int(q_ns)]
            except (TypeError, ValueError):
                continue
            if isinstance(q, dict):
                sizes[c] = (q.get("bs", q.get("bid_size")), q.get("as", q.get("ask_size")))
        if not got:
            return
        # 因果匹配仍用行情自己的 quote_ts；环上另记本机收到时刻，供 OCIM-01 双时间戳。
        recv_ns = time.time_ns()
        self.health.note_messages(STREAM_OPRA_QUOTES, len(got), recv_ns)
        self.market_ns = max([self.market_ns, *(q[2] for q in got.values())])
        with self._quotes_lock:
            for c, q in got.items():
                nbbo.append_quote_history(self.quotes, c, q, recv_ns)
                if c in sizes:
                    self.quote_sizes[c] = sizes[c]
                bs, az = sizes.get(c, (None, None))
                self._note_quote_tape(c, q[0], q[1], q[2], bid_size=bs, ask_size=az, received_at=recv_ns, quote_source="live")
            self._quote_gen += 1
            if self._unk_symbols and any(c in self._unk_symbols for c in got):
                self._unk_quote_gen += 1

    def ingest_snapshot_quotes(self, snapshots: dict | None) -> int:
        """Store valid snapshot latestQuote rows into the causal ring. Never invents a quote."""
        n = 0
        latest = self.market_ns
        recv_ns = time.time_ns()
        hit_unk = False
        with self._quotes_lock:
            for symbol, parsed in nbbo.parse_snapshot_quotes(snapshots):
                packed = [parsed["bid"], parsed["ask"], parsed["quote_ts"]]
                nbbo.append_quote_history(self.quotes, symbol, packed, recv_ns)
                self.quote_sizes[symbol] = (parsed.get("bid_size"), parsed.get("ask_size"))
                self._store_pit(symbol, parsed)
                self.prewarmed.add(symbol)
                self.note_quote_watch(symbol, parsed.get("quote_ts") or recv_ns)
                self._note_quote_tape(
                    symbol, parsed["bid"], parsed["ask"], parsed["quote_ts"],
                    bid_size=parsed.get("bid_size"), ask_size=parsed.get("ask_size"),
                    received_at=recv_ns, quote_source="prewarm",
                )
                latest = max(latest, parsed["quote_ts"])
                if self._unk_symbols and symbol in self._unk_symbols:
                    hit_unk = True
                n += 1
            engine = getattr(self, "quote_engine", None)
            if engine is not None:
                engine._bound_quote_rings_unlocked()
            if n:
                self._quote_gen += 1
                if hit_unk:
                    self._unk_quote_gen += 1
        if n:
            self.market_ns = latest
        return n

    def prewarm_underlyings(self) -> list[tuple[str, str]]:
        """(snapshot underlying root, ticker). SPX also warms SPXW; NDX also warms NDXP."""
        root_of = self.snapshot_names()[2]
        return nbbo.prewarm_root_order([(root, ticker) for root, ticker in root_of.items()])

    def prewarm_chain(self, session=None) -> int:
        """Fetch near-spot OPRA snapshots for the watchlist. Live session only; never used for history replay."""
        if self.replay_history or not self.option_live() or not self.opt_day:
            return 0
        names = self.prewarm_underlyings()
        if not names:
            return 0
        sess = session or lm.session()
        # Equities/ETFs stay first; rotate only inside the priority block so SPX
        # cannot consume the request budget before QQQ/SPY/NVDA are warmed.
        equity = [x for x in names if not nbbo.is_index_ticker(x[1]) and not nbbo.is_index_ticker(x[0])]
        index = [x for x in names if x not in equity]
        if equity:
            start = self._prewarm_i % len(equity)
            ordered = equity[start:] + equity[:start] + index
        else:
            start = self._prewarm_i % len(names)
            ordered = names[start:] + names[:start]
        used, stored = 0, 0
        for root, ticker in ordered:
            if used >= nbbo.PREWARM_MAX_REQUESTS:
                break
            spot = self.latest_spot(ticker)
            params = nbbo.snapshot_params(self.opt_day, spot)
            pages = 0
            token = None
            while pages < nbbo.PREWARM_MAX_PAGES and used < nbbo.PREWARM_MAX_REQUESTS:
                req = dict(params)
                if token:
                    req["page_token"] = token
                try:
                    payload = ad._get(f"{of.BASE}/snapshots/{root}", req, sess)
                except Exception:
                    break
                used += 1
                pages += 1
                stored += self.ingest_snapshot_quotes((payload or {}).get("snapshots") or {})
                token = (payload or {}).get("next_page_token")
                if not token:
                    break
            self._prewarm_i = (self._prewarm_i + 1) % len(names)
        # Second pass: quarterly/monthly LEAPS and ±30% strikes. Dynamic trade
        # subscription is independent of both prewarm windows.
        for root, ticker in ordered:
            if used >= nbbo.PREWARM_MAX_REQUESTS:
                break
            spot = self.latest_spot(ticker)
            params = nbbo.snapshot_params_leaps(self.opt_day, spot)
            pages = 0
            token = None
            while pages < nbbo.PREWARM_MAX_PAGES and used < nbbo.PREWARM_MAX_REQUESTS:
                req = dict(params)
                if token:
                    req["page_token"] = token
                try:
                    payload = ad._get(f"{of.BASE}/snapshots/{root}", req, sess)
                except Exception:
                    break
                used += 1
                pages += 1
                snaps = (payload or {}).get("snapshots") or {}
                stored += self.ingest_snapshot_quotes(snaps)
                self.prewarmed_leaps.update(str(sym) for sym in snaps)
                token = (payload or {}).get("next_page_token")
                if not token:
                    break
        return stored

    def _note_quote_tape(
        self,
        symbol: str,
        bid,
        ask,
        quote_ts,
        *,
        bid_size=None,
        ask_size=None,
        received_at: int | None = None,
        quote_source: str = "live",
    ) -> None:
        # 2026-12-29 决策（#415）：报价只放内存供方向判定，停写 nbbo_quotes/，不再堆积待写队列。
        return

    def _note_quote_tape_batch(
        self,
        rows: list[tuple],
        *,
        received_at: int | None = None,
        quote_source: str = "live",
    ) -> None:
        # 2026-12-29 决策（#415）：停写 nbbo_quotes/。
        return

    def quote_tape_dir_path(self) -> Path | None:
        if self.nbbo_tape_dir:
            return Path(self.nbbo_tape_dir)
        if self.nbbo_dir:
            return Path(self.nbbo_dir).parent / "nbbo_quotes"
        return None

    def persist_quote_tape(self) -> int:
        # 2026-12-29 决策（#415）：停写 nbbo_quotes/，已有历史文件不删。
        with self._quote_tape_lock:
            self._quote_tape_pending.clear()
        return 0

    def nbbo_sidecar_path(self, day: str | None = None) -> Path | None:
        day = str(day or getattr(self, "_opt_load_day", None) or self.opt_day or "")[:10]
        if not day:
            return None
        if not self.nbbo_dir:
            return None
        return Path(self.nbbo_dir) / f"{day}.jsonl"

    def _nbbo_keep_large(self, row: dict) -> bool:
        try:
            premium = float(row.get("price") or 0.0) * float(row.get("size") or 0.0) * 100.0
        except (TypeError, ValueError):
            return False
        return premium >= of.BIG

    def _ocim_disk_book(self):
        book = self.ocim01
        return book if book is not None and hasattr(book, "large_records") else None

    def _ocim_live_records(self) -> list[dict]:
        """Pending writes plus compact large-order quotes. Never materializes the day file."""
        book = self.ocim01
        if book is None:
            return []
        if hasattr(book, "pending") and hasattr(book, "large_records"):
            out = list(book.pending())
            seen = {
                self._trade_match_key(r.get("symbol"), r.get("execution_ts"), r.get("price"), r.get("size"))
                for r in out
            }
            for rec in book.large_records():
                key = self._trade_match_key(rec.get("symbol"), rec.get("execution_ts"), rec.get("price"), rec.get("size"))
                if key not in seen:
                    out.append(rec)
            return out
        return list(book.values())

    def _ocim_need_rest_records(self) -> list[dict]:
        """Only records that still need a REST quote or Greeks. Never scans the day book."""
        book = self.ocim01
        if book is None:
            return []
        if hasattr(book, "need_rest_records"):
            since = time.time_ns() - int((REST_SNAPSHOT_MAX_AGE_S + 5) * 1_000_000_000)
            return list(book.need_rest_records(since))
        return [
            rec for rec in self._ocim_live_records()
            if rec.get("bid") is None or rec.get("ask") is None or rec.get("iv") is None or rec.get("delta") is None
        ]

    def _ocim_records_for_keys(self, keys) -> list[dict]:
        """Look up only the trades in this poll/overlay batch."""
        book = self.ocim01
        if book is None or not keys:
            return []
        out = []
        seen = set()
        getter = getattr(book, "get_live_record", None) or getattr(book, "lookup_large", None)
        if getter is None:
            wanted = set(keys)
            for rec in self._ocim_live_records():
                key = (rec.get("symbol"), int(rec.get("execution_ts") or 0), float(rec.get("price") or 0), int(rec.get("size") or 0))
                if key in wanted and key not in seen:
                    seen.add(key)
                    out.append(rec)
            return out
        for key in keys:
            if not key or key in seen:
                continue
            rec = getter(key[0], key[1], key[2], key[3])
            if rec is None:
                continue
            seen.add(key)
            out.append(rec)
        return out

    def iter_ocim01_raw(self, ticker: str | None = None, symbol: str | None = None):
        """On-demand raw OCIM-01 read from disk. Does not cache the day in memory."""
        book = self._ocim_disk_book()
        if book is not None:
            yield from book.iter_disk(ticker=ticker, symbol=symbol)
            return
        path = self.ocim01_path(self.opt_day)
        if path is None or iter_ocim01_jsonl is None:
            return
        want_ticker = str(ticker).upper() if ticker else None
        for rec in iter_ocim01_jsonl(path):
            if symbol and rec.get("symbol") != symbol:
                continue
            if want_ticker:
                und = str(rec.get("underlying") or "").upper()
                if und != want_ticker and not str(rec.get("symbol") or "").startswith(want_ticker):
                    continue
            yield rec

    def load_nbbo_sidecar(self, day: str | None = None) -> int:
        path = self.nbbo_sidecar_path(day)
        self.persisted_nbbo = nbbo.load_records(path, keep=self._nbbo_keep_large) if path else {}
        self.merge_ocim01_quotes_into_nbbo()
        return len(self.persisted_nbbo)

    def merge_ocim01_quotes_into_nbbo(self) -> int:
        """Copy causal OCIM-01 bid/ask onto the NBBO restore map. Never invents quotes."""
        if self.ocim01 is None:
            return 0
        added = 0
        source = self.ocim01.large_records() if hasattr(self.ocim01, "large_records") else self.ocim01.values()
        for rec in source:
            if rec.get("quote_quality") not in (None, "CAUSAL_OK") and rec.get("bid") is None:
                continue
            symbol, ns, price, size = rec.get("symbol"), rec.get("execution_ts"), rec.get("price"), rec.get("size")
            bid, ask, q_ns = rec.get("bid"), rec.get("ask"), rec.get("quote_ts")
            if not symbol or ns is None or price is None or size is None:
                continue
            if bid is None or ask is None or q_ns is None or int(q_ns) > int(ns):
                continue
            key = nbbo.trade_key(symbol, int(ns), float(price), float(size))
            if key in self.persisted_nbbo and self.persisted_nbbo[key].get("bid") is not None:
                continue
            self.persisted_nbbo[key] = {
                "schema": nbbo.SCHEMA,
                "day": self.opt_day,
                "symbol": symbol,
                "ns": int(ns),
                "price": float(price),
                "size": float(size),
                "bid": float(bid),
                "ask": float(ask),
                "quote_ts": int(q_ns),
                "bid_size": rec.get("bid_size"),
                "ask_size": rec.get("ask_size"),
                "quote_quality": rec.get("quote_quality") or "CAUSAL_OK",
                "quote_age_ms": rec.get("quote_age_ms"),
                "iv": rec.get("iv"),
                "delta": rec.get("delta"),
                "gamma": rec.get("gamma"),
                "vega": rec.get("vega"),
                "theta": rec.get("theta"),
                "underlying_price": rec.get("underlying_price"),
                "ocim_direction": rec.get("ocim_direction") or "",
                "ocim_tier": rec.get("ocim_tier") or "",
                "ocim_strategy": rec.get("ocim_strategy") or "",
                "ocim_reason_codes": rec.get("ocim_reason_codes") or "",
                "ocim_group_id": rec.get("ocim_group_id") or "",
            }
            added += 1
        self._rebuild_ocim01_quote_index()
        return added

    def _trade_match_key(self, symbol, ns, price, size) -> tuple | None:
        try:
            if not symbol or ns is None or price is None or size is None:
                return None
            return (str(symbol), int(ns), round(float(price), 8), int(float(size)))
        except (TypeError, ValueError):
            return None

    def _ocim01_causal_quote(self, rec: dict | None) -> dict | None:
        if not isinstance(rec, dict):
            return None
        symbol, ns, price, size = rec.get("symbol"), rec.get("execution_ts"), rec.get("price"), rec.get("size")
        bid, ask, q_ns = rec.get("bid"), rec.get("ask"), rec.get("quote_ts")
        if self._trade_match_key(symbol, ns, price, size) is None:
            return None
        if bid is None or ask is None or q_ns is None:
            return None
        try:
            if int(q_ns) > int(ns) or float(bid) < 0 or float(ask) <= 0 or float(ask) <= float(bid):
                return None
        except (TypeError, ValueError):
            return None
        return rec

    def _index_ocim01_quote_record(self, rec: dict | None) -> None:
        causal = self._ocim01_causal_quote(rec)
        if not causal:
            return
        key = self._trade_match_key(causal.get("symbol"), causal.get("execution_ts"), causal.get("price"), causal.get("size"))
        if key is None:
            return
        prev = self._ocim01_quote_index.get(key)
        if prev is None or (prev.get("quote_quality") != "CAUSAL_OK" and causal.get("quote_quality") == "CAUSAL_OK"):
            self._ocim01_quote_index[key] = causal
        event_key = causal.get("event_key")
        if event_key:
            self._ocim01_quote_index[("event_key", str(event_key))] = causal
        self._ocim01_quote_index_ready = True

    def _rebuild_ocim01_quote_index(self) -> int:
        index: dict[tuple, dict] = {}
        if self.ocim01 is None:
            self._ocim01_quote_index = index
            self._ocim01_quote_index_ready = True
            return 0
        source = self.ocim01.large_records() if hasattr(self.ocim01, "large_records") else self.ocim01.values()
        for rec in source:
            causal = self._ocim01_causal_quote(rec)
            if not causal:
                continue
            key = self._trade_match_key(causal.get("symbol"), causal.get("execution_ts"), causal.get("price"), causal.get("size"))
            if key is None:
                continue
            prev = index.get(key)
            if prev is None or (prev.get("quote_quality") != "CAUSAL_OK" and causal.get("quote_quality") == "CAUSAL_OK"):
                index[key] = causal
            event_key = causal.get("event_key")
            if event_key:
                index[("event_key", str(event_key))] = causal
        self._ocim01_quote_index = index
        self._ocim01_quote_index_ready = True
        return len(index)

    def lookup_ocim01_quote(self, symbol, ns, price, size, event_key: str | None = None) -> dict | None:
        book = self.ocim01
        if book is not None and hasattr(book, "lookup_causal_quote"):
            rec = book.lookup_causal_quote(symbol, ns, price, size, event_key)
            causal = self._ocim01_causal_quote(rec)
            if causal is not None:
                return causal
            rec = book.lookup_large(symbol, ns, price, size, event_key) if hasattr(book, "lookup_large") else None
            return self._ocim01_causal_quote(rec)
        if not self._ocim01_quote_index_ready:
            with self._ocim01_quote_index_lock:
                if not self._ocim01_quote_index_ready:
                    self._rebuild_ocim01_quote_index()
        rec = None
        if event_key:
            rec = self._ocim01_quote_index.get(("event_key", str(event_key)))
        if rec is None:
            key = self._trade_match_key(symbol, ns, price, size)
            rec = self._ocim01_quote_index.get(key) if key else None
        return self._ocim01_causal_quote(rec)

    def hydrate_row_from_ocim01(self, row: dict | None) -> bool:
        """Copy a locally recorded causal bid/ask onto a display row. Never uses a post-trade quote."""
        if not isinstance(row, dict) or not row.get("symbol") or row.get("ns") is None:
            return False
        existing_q = row.get("q")
        existing_ready = causal_quote_ready(existing_q, row.get("ns"), max_age_ms=10**12)
        rec = self.lookup_ocim01_quote(row.get("symbol"), row.get("ns"), row.get("price"), row.get("size"), row.get("event_key"))
        if rec is None:
            saved = self.persisted_nbbo.get(nbbo.trade_key(row["symbol"], row["ns"], row["price"], row["size"]))
            rec = saved if saved and saved.get("bid") is not None else None
            if rec is not None:
                q_ns = rec.get("quote_ts")
                if q_ns is None or int(q_ns) > int(row["ns"]):
                    rec = None
        if rec is None:
            return False
        q_ns = int(rec["quote_ts"] if rec.get("quote_ts") is not None else rec.get("ns") or 0)
        if q_ns > int(row["ns"]):
            return False
        if existing_ready:
            # Keep a valid recorded causal quote; never replace it with a later snapshot.
            return False
        row["q"] = [float(rec["bid"]), float(rec["ask"]), q_ns]
        if rec.get("bid_size") is not None:
            row["bid_size"] = rec.get("bid_size")
        if rec.get("ask_size") is not None:
            row["ask_size"] = rec.get("ask_size")
        for field in ("quote_quality", "quote_age_ms", "iv", "delta", "gamma", "vega", "theta", "underlying_price"):
            if rec.get(field) is not None and row.get(field) is None:
                row[field] = rec.get(field)
        if rec.get("quote_quality"):
            row["quote_quality"] = rec.get("quote_quality")
        self.judge(row)
        return True

    def hydrate_ocim01_quotes(self, rows: list[dict] | None = None) -> int:
        """Hydrate REST/restart display rows from local OCIM-01. Safe to call after backfill."""
        day_key = str(getattr(self, "_opt_load_day", None) or self.opt_day or "")[:10]
        if self.ocim01_dir and (self._ocim01_loaded_day != day_key):
            self.load_ocim01_sidecar(day_key or self.opt_day)
        else:
            self._rebuild_ocim01_quote_index()
            self.merge_ocim01_quotes_into_nbbo()
        todo = list(rows) if rows is not None else list(self.options.all())
        n = 0
        for row in todo:
            if self.hydrate_row_from_ocim01(row):
                n += 1
        if n:
            self.options.changed += 1
            self._quote_gen += 1
        return n

    def load_ocim01_sidecar(self, day: str | None = None) -> int:
        """Stream today's OCIM-01 file from disk. Raw records stay on disk."""
        if not HAS_OCIM01 or self.ocim01 is None:
            return 0
        day_key = str(day or self._opt_load_day or self.opt_day or "")[:10]
        loaded = 0
        book = self._ocim_disk_book()
        if book is not None:
            if day_key:
                book._index_ready_day = None
            loaded = book.rebuild_index() if self.ocim01_dir and day_key else 0
            book.load_large_from_index()
        else:
            path = self.ocim01_path(day)
            stream = iter_ocim01_jsonl(path) if path is not None and iter_ocim01_jsonl is not None else ()
            with self.ocim01.lock:
                for rec in stream:
                    if not isinstance(rec, dict):
                        continue
                    key = ocim01_record_key(rec) if ocim01_record_key else rec.get("event_key")
                    if not key:
                        continue
                    if is_large_record and not is_large_record(rec):
                        loaded += 1
                        self._ocim01_persisted_keys.add((str(key), rec.get("quote_quality"), rec.get("bid"), rec.get("ask"), rec.get("record_status")))
                        continue
                    old = self.ocim01.rows.get(str(key))
                    if old is not None and self._ocim01_causal_quote(old) and not self._ocim01_causal_quote(rec):
                        loaded += 1
                        continue
                    self.ocim01.rows[str(key)] = rec
                    loaded += 1
                    self._ocim01_persisted_keys.add((str(key), rec.get("quote_quality"), rec.get("bid"), rec.get("ask"), rec.get("record_status")))
        self._ocim01_loaded_day = day_key or None
        self._rebuild_ocim01_quote_index()
        self.merge_ocim01_quotes_into_nbbo()
        return loaded

    def restore_option_prints_from_ocim01(self) -> int:
        """Rebuild today's ≥$200k display prints from the local OCIM-01 sidecar after restart."""
        if self.replay_history or self.ocim01 is None:
            return 0
        prev_allow = self._allow_rest_snapshot
        self._allow_rest_snapshot = False  # 重启回补不用此刻 REST 快照
        found = []
        try:
            return self._restore_option_prints_from_ocim01_locked(prev_allow)
        finally:
            self._allow_rest_snapshot = prev_allow

    def _restore_option_prints_from_ocim01_locked(self, prev_allow: bool) -> int:
        found = []
        source = self.ocim01.large_records() if hasattr(self.ocim01, "large_records") else self.ocim01.values()
        for rec in source:
            if rec.get("is_cancel"):
                continue
            premium = rec.get("premium")
            try:
                premium = float(premium)
            except (TypeError, ValueError):
                continue
            if premium < of.BIG:
                continue
            symbol, ns, price, size = rec.get("symbol"), rec.get("execution_ts"), rec.get("price"), rec.get("size")
            if not symbol or ns is None or price is None or size is None:
                continue
            flags = rec.get("condition_flags") or {}
            trade = {
                "symbol": symbol,
                "premium": premium,
                "size": size,
                "price": price,
                "multi": bool(flags.get("multi_leg") or rec.get("multi")),
                "time": pd.Timestamp(int(ns), tz="UTC").isoformat(),
                "codes": rec.get("condition") or "",
                "how": "",
                "exchange": rec.get("exchange") or "",
                "trade_id": rec.get("trade_id"),
            }
            got = self.option_trade(trade)
            if got:
                found.append(got)
                row = got[1]
                self._ocim01_restored_keys.add(self._rest_snapshot_trade_key(row.get("symbol"), row.get("ns"), row.get("price"), row.get("size")))
        fresh = self.options.add(dedupe_found(found))
        if fresh:
            self.apply_persisted_nbbo()
            self.hydrate_ocim01_quotes()
            self.apply_saved_rest_fallback_quotes()
        self._allow_rest_snapshot = prev_allow
        return len(fresh)

    def restore_option_prints_from_nbbo(self, day: str | None = None) -> int:
        """Rebuild displayed option prints from nbbo/<day>.jsonl large-order rows.

        History must not depend on ocim01 or nbbo_quotes. Those folders may be empty.
        """
        if day:
            self.load_nbbo_sidecar(day)
        found = []
        saved_rows = getattr(self, "persisted_nbbo", {}) or {}
        rows = list(saved_rows.values()) if isinstance(saved_rows, dict) else list(saved_rows)
        for saved in rows:
            symbol, ns, price, size = saved.get("symbol"), saved.get("ns"), saved.get("price"), saved.get("size")
            if not symbol or ns is None or price is None or size is None:
                continue
            try:
                premium = float(saved.get("premium") or float(price) * float(size) * 100.0)
            except (TypeError, ValueError):
                continue
            trade = {
                "symbol": symbol,
                "premium": premium,
                "size": size,
                "price": price,
                "multi": bool(saved.get("multi")),
                "time": pd.Timestamp(int(ns), tz="UTC").isoformat(),
                "codes": saved.get("codes") or saved.get("condition") or "",
                "how": saved.get("how") or "",
                "exchange": saved.get("exchange") or "",
                "trade_id": saved.get("trade_id"),
            }
            got = self.option_trade(trade)
            if got:
                found.append(got)
        have = set()
        for row in self.options.all():
            try:
                have.add((str(row.get("symbol") or ""), int(row.get("ns") or 0), float(row.get("price") or 0), float(row.get("size") or 0)))
            except (TypeError, ValueError):
                continue
        found = [item for item in found if (str(item[1].get("symbol") or ""), int(item[1].get("ns") or 0), float(item[1].get("price") or 0), float(item[1].get("size") or 0)) not in have]
        fresh = self.options.add(dedupe_found(found)) if found else []
        if fresh:
            self.apply_persisted_nbbo()
        return len(fresh)

    def apply_persisted_nbbo(self) -> int:
        """Restore captured pre-trade bid/ask/quote_ts onto rows that still lack a causal quote."""
        restored = 0
        for row in self.options.all():
            if causal_quote_ready(row.get("q"), row.get("ns")):
                continue
            saved = self.persisted_nbbo.get(nbbo.trade_key(row["symbol"], row["ns"], row["price"], row["size"]))
            if not saved:
                continue
            q_ns = saved.get("quote_ts")
            if q_ns is None or int(q_ns) > int(row["ns"]):
                continue
            row["q"] = [float(saved["bid"]), float(saved["ask"]), int(q_ns)]
            if saved.get("bid_size") is not None:
                row["bid_size"] = saved.get("bid_size")
            if saved.get("ask_size") is not None:
                row["ask_size"] = saved.get("ask_size")
            for key in ("ocim_direction", "ocim_tier", "ocim_strategy", "ocim_reason_codes", "ocim_group_id"):
                if saved.get(key):
                    row[key] = saved[key]
            self.judge(row)
            restored += 1
        if restored:
            self.options.changed += 1
        return restored

    def persist_nbbo_sidecar(self, force: bool = False) -> int:
        """Write captured causal quotes + OCIM fields. Does not touch raw archive CSVs."""
        if self.replay_history or not self.opt_day or not self.nbbo_dir:
            return 0
        now = time.time()
        if not force and now - self._nbbo_saved_at < 2:
            return 0
        path = self.nbbo_sidecar_path(self.opt_day)
        if path is None:
            return 0
        by_leg = {}
        for order in self.orders or []:
            for leg in order.get("legs") or []:
                if leg.get("symbol"):
                    by_leg[leg["symbol"]] = order
        records = []
        seen = set()
        for row in self.options.all():
            rec = nbbo.record_from_row(row | {"day": self.opt_day}, by_leg.get(row.get("symbol")))
            if not rec:
                continue
            key = nbbo.trade_key(rec["symbol"], rec["ns"], rec["price"], rec["size"])
            seen.add(key)
            records.append(rec)
            self.persisted_nbbo[key] = rec
        if HAS_OCIM01 and self.ocim01 is not None:
            source = self.ocim01.large_records() if hasattr(self.ocim01, "large_records") else self.ocim01.values()
            pending = self.ocim01.pending() if hasattr(self.ocim01, "pending") else []
            for rec in list(source) + list(pending):
                if rec.get("quote_quality") != "CAUSAL_OK":
                    continue
                if rec.get("bid") is None or rec.get("ask") is None or rec.get("quote_ts") is None:
                    continue
                if int(rec["quote_ts"]) > int(rec.get("execution_ts") or 0):
                    continue
                key = nbbo.trade_key(rec.get("symbol"), int(rec["execution_ts"]), float(rec["price"]), float(rec["size"]))
                if key in seen:
                    continue
                payload = {
                    "schema": nbbo.SCHEMA,
                    "day": self.opt_day,
                    "symbol": rec.get("symbol"),
                    "ns": int(rec["execution_ts"]),
                    "price": float(rec["price"]),
                    "size": float(rec["size"]),
                    "bid": float(rec["bid"]),
                    "ask": float(rec["ask"]),
                    "quote_ts": int(rec["quote_ts"]),
                    "bid_size": rec.get("bid_size"),
                    "ask_size": rec.get("ask_size"),
                    "underlying_price": rec.get("underlying_price"),
                    "iv": rec.get("iv"),
                    "delta": rec.get("delta"),
                    "gamma": rec.get("gamma"),
                    "vega": rec.get("vega"),
                    "theta": rec.get("theta"),
                    "ocim_direction": "",
                    "ocim_tier": "",
                    "ocim_strategy": "",
                    "ocim_reason_codes": "",
                    "ocim_group_id": "",
                }
                seen.add(key)
                records.append(payload)
                if self._nbbo_keep_large(payload):
                    self.persisted_nbbo[key] = payload
        for key, old in self.persisted_nbbo.items():
            if key not in seen:
                records.append(old)
        if not records:
            self._nbbo_saved_at = now
            return 0
        nbbo.persist_records(path, records)
        self._nbbo_saved_at = now
        self._nbbo_dirty = False
        return len(records)

    def _store_pit(self, symbol: str, parsed: dict) -> None:
        row = {
            "quote_ts": parsed.get("quote_ts"),
            "iv": parsed.get("iv"),
            "delta": parsed.get("delta"),
            "gamma": parsed.get("gamma"),
            "vega": parsed.get("vega"),
            "theta": parsed.get("theta"),
            "underlying_price": parsed.get("underlying_price"),
            "greeks_asof": parsed.get("greeks_asof", parsed.get("quote_ts")),
        }
        buf = self.pit[str(symbol)]
        if buf and buf[-1].get("quote_ts") == row["quote_ts"]:
            buf[-1] = row
        else:
            buf.append(row)
            if len(buf) > nbbo.QUOTE_HISTORY_MAX:
                del buf[:-nbbo.QUOTE_HISTORY_MAX]

    def pit_before(self, symbol: str, trade_ns: int) -> dict:
        chosen = {}
        for row in self.pit.get(str(symbol), ()):
            asof = row.get("greeks_asof", row.get("quote_ts"))
            if asof is None or int(asof) > int(trade_ns):
                continue
            chosen = row
        if chosen:
            return chosen
        spot = None
        matched = of.OCC.match(str(symbol) or "")
        ticker = self.snapshot_names()[2].get(matched[1]) if matched else None
        if ticker:
            spot = self.latest_spot(ticker)
        return {"underlying_price": spot} if spot is not None else {}

    def record_ocim01_from_display(self, found: list) -> None:
        trades = []
        for item in found or ():
            row = item[1] if isinstance(item, tuple) and len(item) == 2 else item
            if not isinstance(row, dict):
                continue
            trades.append({
                "symbol": row.get("symbol"),
                "premium": row.get("money"),
                "size": row.get("size"),
                "multi": row.get("multi"),
                "time": row.get("ns"),
                "price": row.get("price"),
                "codes": row.get("codes"),
                "exchange": row.get("exchange"),
                "trade_id": row.get("trade_id"),
            })
        self.record_ocim01_trades(trades)

    def record_ocim01_trades(self, trades: list[dict], received_at: int | None = None) -> int:
        if not HAS_OCIM01 or self.ocim01 is None or build_record is None:
            return 0
        n = 0
        stored_recs = []
        recv = int(received_at if received_at is not None else time.time_ns())
        watched_roots = set(self.snapshot_names()[2])
        for t in trades or ():
            symbol = t.get("symbol")
            matched = of.OCC.match(str(symbol or ""))
            watched = bool(matched and matched[1] in watched_roots)
            premium = float(t.get("premium") or 0.0)
            codes = t.get("codes")
            if is_subthreshold_candidate and not is_subthreshold_candidate(
                premium, codes, watched=watched, display_min=of.BIG
            ):
                continue
            raw_time = t.get("time")
            try:
                ns = int(raw_time) if isinstance(raw_time, (int, float)) and not isinstance(raw_time, bool) else sides.trade_ns(raw_time)
            except Exception:
                continue
            engine = getattr(self, "quote_engine", None)
            attached = None
            if t.get("causal_bid") is not None and t.get("causal_ask") is not None and t.get("causal_quote_ts") is not None:
                attached = {
                    "bid": t.get("causal_bid"),
                    "ask": t.get("causal_ask"),
                    "quote_ts": t.get("causal_quote_ts"),
                    "quote_received_at": t.get("causal_quote_received_at"),
                }
            if symbol:
                self.capture_trade_causal_quote(symbol, ns, float(t["price"]), float(t["size"]), attached=attached)
            q = self.quote(symbol, ns, float(t["price"]), float(t["size"])) if symbol else None
            bid = ask = q_ns = None
            if q:
                bid, ask, q_ns = _quote_tuple(q)
            live = bool(q and nbbo.quote_valid_for_direction(bid, ask, q_ns, ns))
            if engine is not None and engine.started and not live and not self.replay_history:
                engine.hold_pending(t, ns=ns, premium=premium, received_at=recv)
                continue
            quote_recv = None
            if symbol and q_ns is not None:
                ring_q = self.lookup_causal_quote(symbol, ns)
                if ring_q is not None and int(ring_q[2]) == int(q_ns):
                    quote_recv = self.lookup_causal_quote_recv(symbol, ns)
            # Tests and history replay stamp trade received_at next to execution_ts.
            # Live ingest stamps wall clock. Mixing those clocks would mark a
            # causal quote as EARLY_QUOTE_LATE_RECEIVE. Keep both stamps only
            # when they belong to the same clock family.
            if quote_recv is not None and recv is not None and int(quote_recv) > int(recv):
                trade_live = abs(int(recv) - time.time_ns()) < 3_600_000_000_000
                quote_live = abs(int(quote_recv) - time.time_ns()) < 3_600_000_000_000
                if trade_live != quote_live:
                    quote_recv = None
            pit = self.pit_before(symbol, ns) if symbol else {}
            rec = build_record(
                source="live_8765",
                symbol=symbol,
                price=t.get("price"),
                size=t.get("size"),
                execution_ts=ns,
                received_at=recv,
                condition=codes,
                exchange=t.get("exchange"),
                trade_id=t.get("trade_id"),
                report_ts=t.get("report_ts"),
                bid=bid,
                ask=ask,
                bid_size=(self.quote_sizes.get(symbol) or (None, None))[0] if symbol else None,
                ask_size=(self.quote_sizes.get(symbol) or (None, None))[1] if symbol else None,
                quote_ts=q_ns,
                quote_received_at=quote_recv,
                trade_received_at=recv,
                underlying=self.snapshot_names()[2].get(matched[1]) if matched else None,
                underlying_price=pit.get("underlying_price"),
                iv=pit.get("iv"),
                delta=pit.get("delta"),
                gamma=pit.get("gamma"),
                vega=pit.get("vega"),
                theta=pit.get("theta"),
                greeks_asof=pit.get("greeks_asof"),
                oi=self.oi.get(symbol) if symbol else None,
                display_min=of.BIG,
            )
            rec["quote_source"] = "ws" if live else "none"
            rec["quote_lag_ms"] = None if q_ns is None else int(round((int(q_ns) - int(ns)) / 1_000_000.0))
            rec["side"] = self._record_side(symbol, t, ns, bid, ask, q_ns, live)
            stored = self.ocim01.upsert(rec) or rec
            stored_recs.append(stored)
            self._index_ocim01_quote_record(stored)
            n += 1
            if engine is not None:
                engine.note_recorded_trade(
                    {"symbol": symbol, "ns": ns, "price": t.get("price"), "size": t.get("size"),
                     "premium": premium, "ticker": self.snapshot_names()[2].get(matched[1]) if matched else None},
                    live_quote=live,
                    quote_source=rec.get("quote_source") or "",
                )
        if n:
            self._ocim01_dirty = True
            self._nbbo_dirty = True
            # Only the prints recorded just now. fill_rest_snapshot_fallback overlays its own rows,
            # so rescanning every print on screen for each trade added nothing but time.
            self._overlay_ocim01_rest_fallback(self.options.option_prints(stored_recs), stored_recs)
        return n

    def ocim01_companion_rows(self, display_rows: list[dict]) -> list[dict]:
        """Sub-threshold multi-leg companions from OCIM-01, used only for pairing/classification."""
        if not HAS_OCIM01 or self.ocim01 is None:
            return []
        display_keys = {
            (r.get("symbol"), int(r.get("ns") or 0), float(r.get("price") or 0), int(r.get("size") or 0))
            for r in display_rows or ()
        }
        multi_windows: dict[str, list[int]] = defaultdict(list)
        for r in display_rows or ():
            if r.get("multi"):
                multi_windows[str(r.get("ticker") or "")].append(int(r.get("ns") or 0))
        if not multi_windows:
            return []
        window_ns = 5_000_000  # OCIM V3 PAIR_WINDOW_MS
        from quant_lab.ocim_v3.disk_book import in_spans, time_spans
        near = {tk: time_spans(stamps, window_ns) for tk, stamps in multi_windows.items()}
        out = []
        seen: dict[tuple, int] = {}
        if hasattr(self.ocim01, "companion_records"):
            companion_src = self.ocim01.companion_records(multi_windows, window_ns)
        else:
            companion_src = self.ocim01.values()
        for rec in companion_src:
            flags = rec.get("condition_flags") or {}
            if not (flags.get("multi_leg") or flags.get("stock_tied") or rec.get("below_display_threshold")):
                continue
            symbol = rec.get("symbol")
            ns = rec.get("execution_ts")
            price, size = rec.get("price"), rec.get("size")
            if not symbol or ns is None or price is None or size is None:
                continue
            key = (symbol, int(ns), float(price), int(size))
            if key in display_keys:
                continue
            parsed = of.parse(str(symbol))
            matched = of.OCC.match(str(symbol))
            ticker = rec.get("underlying") or (self.snapshot_names()[2].get(matched[1]) if matched else None)
            if not parsed or not ticker or ticker not in multi_windows:
                continue
            if not in_spans(near[ticker], int(ns)):
                continue
            bid, ask, q_ns = rec.get("bid"), rec.get("ask"), rec.get("quote_ts")
            q = [bid, ask, q_ns] if bid is not None and ask is not None and q_ns is not None else [None, None, None]
            # 同一笔陪衬腿每次都用同一个负号编号；按顺序现编会让所有组合的编号一起变
            nth = seen[key] = seen.get(key, 0) + 1
            cid = self._companion_ids.setdefault((*key, nth), -len(self._companion_ids) - 1)
            row = {
                "id": cid,
                "ns": int(ns),
                "time": pd.Timestamp(int(ns), tz="UTC").tz_convert(ad.NY).strftime("%H:%M:%S"),
                "ticker": ticker,
                "right": parsed["right"],
                "strike": parsed["strike"],
                "exp": parsed["expiration"],
                "price": float(price),
                "size": int(size),
                "money": float(rec.get("premium") or float(price) * int(size) * 100),
                "multi": True,
                "symbol": symbol,
                "side": "unk",
                "q": q,
                "deep": False,
                "how": "",
                "codes": rec.get("condition") or "",
                "ultra": False,
                "_companion": True,
            }
            out.append(row)
        return out

    def fetch_ocim01_legs(self, symbols: list[str], start: pd.Timestamp) -> int:
        """Fetch unfiltered / multi-leg candidates before the $200k display filter."""
        if self.replay_history or not symbols or not self.opt_bounds:
            return 0
        end = min(pd.Timestamp.now(tz=ad.NY) + pd.Timedelta(seconds=30), self.opt_bounds[1] + of.LATE)
        if start >= end:
            return 0
        try:
            raw = of.option_trades(symbols, (start, end - of.LATE), self.multi, self.void, lm.session(), min_premium=0.0, keep_void=True)
        except Exception:
            return 0
        n = self.record_ocim01_trades(raw)
        self.fill_rest_snapshot_fallback()
        return n

    def poll_ocim01_legs(self, ex, back: int) -> None:
        if self.replay_history or not self.opt_bounds:
            return
        start = max(self.opt_bounds[0], pd.Timestamp.now(tz=ad.NY) - pd.Timedelta(seconds=back))
        names = []
        for part in list(self.traded.values()):
            names.extend(part)
        names = list(dict.fromkeys(names))
        if not names:
            return
        list(ex.map(lambda x: self.fetch_ocim01_legs(x, start), [names[i:i + 100] for i in range(0, len(names), 100)]))

    def ocim01_path(self, day: str | None = None) -> Path | None:
        day = str(day or getattr(self, "_opt_load_day", None) or self.opt_day or "")[:10]
        if not day or not self.ocim01_dir or ocim01_sidecar_path is None:
            return None
        return Path(self.ocim01_dir) / f"{day}.jsonl"

    def persist_ocim01_sidecar(self, force: bool = False) -> int:
        """Append new OCIM-01 rows. Never rewrite or truncate today's JSONL."""
        if self.replay_history or not self.ocim01_dir or self.ocim01 is None:
            return 0
        now = time.time()
        if not force and now - self._ocim01_saved_at < 2:
            return 0
        path = self.ocim01_path(self.opt_day)
        if path is None:
            return 0
        day = str(self.opt_day or "")[:10]
        if self._ocim01_loaded_day != day:
            self.load_ocim01_sidecar(day)
        book = self._ocim_disk_book()
        if book is not None:
            new_rows = book.take_pending()
        else:
            new_rows = []
            for rec in self.ocim01.values():
                key = ocim01_record_key(rec) if ocim01_record_key else rec.get("event_key")
                mark = (str(key), rec.get("quote_quality"), rec.get("bid"), rec.get("ask"), rec.get("record_status"))
                if mark in self._ocim01_persisted_keys:
                    continue
                new_rows.append(rec)
                self._ocim01_persisted_keys.add(mark)
        if not new_rows:
            existing = False
            try:
                from quant_lab.live_record_io import day_has_files
                existing = bool(self.ocim01_dir and day and day_has_files(self.ocim01_dir, day))
            except Exception:
                existing = path.is_file() and path.stat().st_size > 0
            pending_empty = True
            if book is None:
                pending_empty = not self.ocim01.values()
            if existing and pending_empty:
                # Restart raced persist before reload: keep the existing file intact.
                self._ocim01_saved_at = now
                return 0
            self._ocim01_saved_at = now
            self._ocim01_dirty = False
            return 0
        try:
            from quant_lab.live_record_io import append_day_records
            n = append_day_records(self.ocim01_dir, day, new_rows)
        except Exception:
            # Never fall back to appending the legacy ``<day>.jsonl``.
            if book is not None:
                book.restore_pending(new_rows)
            return 0
        if book is not None:
            book.index_pending(new_rows)
        self._ocim01_saved_at = now
        self._ocim01_dirty = False
        return n

    # ---------- 暗池 ----------
    def dark_trades(self, symbols: list[str], start: pd.Timestamp, end: pd.Timestamp, *, track_backfill: bool = False) -> None:
        """按股票分开取 SIP 成交。多代码接口按字母分页，AVGO/NVDA 会把额度用完，QQQ/SPY 的 $1M+ 暗池会漏掉。"""
        names = [s for s in symbols or [] if s]
        if len(names) > 1:
            failed = []

            def one(sym):
                try:
                    self.dark_trades([sym], start, end, track_backfill=track_backfill)
                except Exception as exc:  # noqa: BLE001
                    failed.append(sym)
                    print(f"dark fetch {sym}: {ss.fetch_error(exc)}", flush=True)

            list(dark_fetch_pool().map(one, names))
            if failed and len(failed) == len(names):
                raise RuntimeError("dark fetch failed for " + ",".join(failed))
            return
        if not names:
            return
        symbol = names[0]
        from quant_lab.alpaca_tier import is_free, sip_history_end
        # Dark-pool / TRF prints are SIP. Free tier may only read SIP older than 15 minutes.
        if is_free():
            end = sip_history_end(end)
        if pd.Timestamp(start) >= pd.Timestamp(end):
            return pd.Timestamp(end)
        params = {"symbols": symbol, "start": ad._iso(start), "end": ad._iso(end), "limit": 10000, "feed": "sip"}
        last_trade_at = None
        for page in ad._paged(f"{ad.BASE}/trades", params, "trades", lm.session()):
            found = []
            inserted_min = None
            for s, rows in (page or {}).items():
                self.health.note_messages(STREAM_SIP_EQUITY, len(rows or []))
                for r in rows:
                    # 记下全部成交（含场内）的时间与价格，tick 规则的「上一笔不同成交价」按成交时间排序取，
                    # 不受分页重叠、晚到补报或并发补数的先后影响
                    ns, price, size = sides.trade_ns(r["t"]), float(r["p"]), float(r["s"])
                    if self._note_print(s, ns, price, trade=r):
                        inserted_min = ns if inserted_min is None else min(inserted_min, ns)
                    t = pd.Timestamp(r["t"]).tz_convert(ad.NY)
                    if last_trade_at is None or t > last_trade_at:
                        last_trade_at = t
                    if r.get("x") != ad.OFF_EXCHANGE or r["p"] * r["s"] < DARK_BIG:
                        continue
                    night = t < self.bounds[0] - db.PRE_OPEN
                    trade_id, exchange = tape_trade_id(r.get("i", r.get("id", r.get("trade_id")))), str(r.get("x") or "")
                    key = dark_print_key(s, ns, price, size, exchange, trade_id)
                    if r.get("u") in db.VOID:
                        self.dark.drop(key)
                        continue
                    found.append((key, {"ns": ns, "time": t.strftime("%H:%M:%S"), "ticker": s, "price": price, "size": size, "money": price * size,
                                        "when": "夜盘" if night else "盘前" if t < self.bounds[0] else "盘后" if t >= self.bounds[1] else "", "side": "unk", "at": t,
                                        "prev": None, "ultra": ultra("dark", s, price * size),
                                        "conditions": list(r.get("c") or []), "exchange": exchange, "trade_id": trade_id}))
            if found and self.dark_fallback_day and not self._dark_carry_day:
                self.dark = Book()
                self.colorless = []
                self.dark_fallback_day = None
                self.dark_sync = None
            fresh = self.dark.add(dedupe_found(found))
            self.colorless += fresh
            if fresh:
                self._dark_dirty = True
            self._refresh_dark_prev_after(symbol, fresh, inserted_min)
            if track_backfill and last_trade_at is not None:
                self._dark_backfill_from[symbol] = last_trade_at - pd.Timedelta(seconds=OVERLAP)
        return pd.Timestamp(end)

    def _note_print(self, symbol: str, ns: int, price: float, trade: dict | None = None) -> bool:
        """记录一笔成交（任何交易所）。同一 (ns, price) 重复出现（分页重叠）只记一次，不影响 tick 规则。
        取消/更正、Prior Reference、均价、乱序成交不进入 tick 参照序列。"""
        if trade is not None and not dsr.tick_reference_ok(trade):
            return False
        with self.dark_prints_lock:
            seq = self.dark_prints.setdefault(symbol, [])
            i = bisect.bisect_right(seq, (ns, price))
            if i and seq[i - 1] == (ns, price):
                return False
            seq.insert(i, (ns, price))
            return True

    def _note_opt_print(self, symbol: str, ns: int, price: float) -> None:
        """记录一笔期权成交（≥20 万）。同一 (ns, price) 重复出现只记一次。"""
        seq = self.opt_prints.setdefault(symbol, [])
        i = bisect.bisect_right(seq, (ns, price))
        if i and seq[i - 1] == (ns, price):
            return
        seq.insert(i, (ns, price))

    def prev_opt_price(self, symbol: str, ns: int, price: float) -> float | None:
        """期权 tick 规则参照：同一合约成交时间严格早于 ns 的最近一个与 price 不同的成交价。"""
        seq = self.opt_prints.get(symbol) or []
        i = bisect.bisect_left(seq, (ns, float("-inf")))
        for j in range(i - 1, -1, -1):
            if seq[j][1] != price:
                return seq[j][1]
        return None

    def attach_opt_prev(self, o: dict) -> None:
        """给单腿期权单记下上一笔不同成交价（中间价 / 缺报价时的 tick 规则兜底）。"""
        if o.get("multi") or len(o.get("legs") or []) != 1:
            return
        leg = o["legs"][0]
        try:
            leg["prev"] = self.prev_opt_price(leg["symbol"], int(o.get("ns") or 0), float(cn.price(leg)))
        except Exception:  # noqa: BLE001
            leg["prev"] = None

    def prev_different_price(self, symbol: str, ns: int, price: float) -> float | None:
        """tick 规则参照：成交时间严格早于 ns 的最近一个与 price 不同的成交价；没有则 None。"""
        got = self.prev_different_trade(symbol, ns, price)
        return None if got is None else got[1]

    def prev_different_trade(self, symbol: str, ns: int, price: float) -> tuple[int, float] | None:
        """Same as prev_different_price, plus the preceding trade timestamp."""
        with self.dark_prints_lock:
            seq = self.dark_prints.get(symbol) or ()
            return _prev_from_seq(seq, ns, price)

    def _apply_prev_fields(self, row: dict, local: tuple[int, float] | None) -> None:
        saved_prev = row.get("prev")
        saved_ns = row.get("prev_ns")
        if local is None:
            return
        local_ns, local_px = local
        if saved_prev is None:
            row["prev"] = local_px
            row["prev_ns"] = local_ns
            return
        try:
            saved_ns_i = int(saved_ns) if saved_ns is not None else None
        except (TypeError, ValueError):
            saved_ns_i = None
        if saved_ns_i is None:
            if float(saved_prev) == float(local_px):
                row["prev_ns"] = local_ns
            return
        if local_ns >= saved_ns_i:
            row["prev"] = local_px
            row["prev_ns"] = local_ns

    def refresh_dark_prev(self, rows: list[dict] | None = None) -> None:
        """补数 / 晚到成交后，重新给已有暗池大单算上一笔不同成交价。
        本地序列没有更早成交时（例如重启后）保留已保存的 prev，绝不写成 None。
        本地与已保存都有时，取时间戳更晚的那一笔参照。
        默认扫全书；传入 rows 时只更新这些行。扫描成交序列时不复制整表。"""
        targets = self.dark.all() if rows is None else rows
        by_symbol: dict[str, list[dict]] = defaultdict(list)
        for row in targets:
            by_symbol[str(row.get("ticker") or "")].append(row)
        with self.dark_prints_lock:
            for symbol, group in by_symbol.items():
                seq = self.dark_prints.get(symbol) or ()
                for row in group:
                    local = _prev_from_seq(seq, int(row["ns"]), float(row["price"]))
                    self._apply_prev_fields(row, local)

    def _refresh_dark_prev_after(self, symbol: str, fresh: list[dict], inserted_min: int | None) -> None:
        """只给新暗池行、以及被晚到成交影响到的同股票行重算 prev。"""
        rows = list(fresh or [])
        seen = {id(row) for row in rows}
        if inserted_min is not None:
            for row in self.dark.dark_rows_for(symbol):
                if id(row) in seen:
                    continue
                try:
                    row_ns = int(row.get("ns") or 0)
                except (TypeError, ValueError):
                    continue
                if row_ns > inserted_min:
                    rows.append(row)
                    seen.add(id(row))
        if rows:
            self.refresh_dark_prev(rows)

    def color_dark(self, ex) -> None:
        """给暗池单查成交前的报价来上色，新的先查。私库对过账的已经有颜色。
        重新查询失败时保留已保存的 q，绝不写成 None。"""
        waiting = sorted((r for r in self.colorless if r["side"] == "unk"), key=lambda r: -r["ns"])
        now, later = waiting[:COLORS], waiting[COLORS:]

        def one(row):
            at = row.get("at")
            if at is None and row.get("ns") is not None:
                at = pd.Timestamp(int(row["ns"]), tz="UTC").tz_convert(ad.NY)
                row["at"] = at
            if at is None:
                return
            q = None
            try:
                q = db.prior_quote(row["ticker"], at, lm.session())
            except Exception:  # noqa: BLE001
                q = None
            if q:
                row["q"] = (q["bp"], q["ap"])
                row["quote_source"] = "NBBO"
                if q.get("t") is not None:
                    row["quote_ts"] = q.get("t")
                if q.get("quote_age_s") is not None:
                    row["quote_age_s"] = q.get("quote_age_s")
            if row.get("prev") is None:
                local = self.prev_different_trade(row["ticker"], row["ns"], float(row["price"]))
                if local is not None:
                    row["prev_ns"], row["prev"] = local
            dsr.apply_side_fields(row)
        known = set(map(id, waiting))
        list(ex.map(one, now))
        self.colorless = later + [r for r in self.colorless if r["side"] == "unk" and id(r) not in known]

    def resolve_dark_dirs(self, ex) -> None:
        """缺方向的暗池单：后台按历史 NBBO → tick 回补。全部未决行都会轮到，含重启后与休市。"""
        pending = []
        now = time.time()
        for row in self.dark.all():
            slim = slim_dark(row)
            if fv.dark_side(slim)["dir"] in ("buy", "sell"):
                dsr.apply_side_fields(row)
                continue
            due = float(row.get("_resolve_next_at") or 0)
            if due > now:
                continue
            pending.append(row)
        pending.sort(key=lambda r: (float(r.get("_resolve_last_at") or 0), int(r.get("ns") or 0)))
        batch = pending[: max(dsr.RESOLVE_BATCH, len(pending))]
        if not batch:
            return
        cache = self.dark_dir_cache
        bounds = self.bounds
        session = None if self.replay_history else lm.session()

        def one(row):
            row["_resolve_last_at"] = time.time()
            try:
                dsr.resolve_row(row, cache=cache, session=session, bounds=bounds, allow_network=not self.replay_history)
                if fv.dark_side(slim_dark(row))["dir"] in ("buy", "sell"):
                    row.pop("_resolve_fail_n", None)
                    row.pop("_resolve_next_at", None)
                else:
                    n = int(row.get("_resolve_fail_n") or 0) + 1
                    row["_resolve_fail_n"] = n
                    row["_resolve_next_at"] = time.time() + min(dsr.RESOLVE_BACKOFF_CAP_S, 2 ** min(n, 6))
            except Exception as exc:  # noqa: BLE001
                ticker = row.get("ticker") or ""
                print(f"dark resolve failed {ticker} ns={row.get('ns')}: {type(exc).__name__}", flush=True)
                dsr.apply_side_fields(row)
                if isinstance(exc, PermissionError):
                    row["_resolve_next_at"] = time.time() + 0.4
                    return
                n = int(row.get("_resolve_fail_n") or 0) + 1
                row["_resolve_fail_n"] = n
                row["_resolve_next_at"] = time.time() + min(dsr.RESOLVE_BACKOFF_CAP_S, 2 ** min(n, 6))

        list(ex.map(one, batch))
        self._dark_dirty = True

    def dark_sidecar_path(self, day: str | None = None) -> Path | None:
        day = str(day or self.day or "")[:10]
        if not day or not self.dark_dir:
            return None
        return Path(self.dark_dir) / f"{day}.jsonl"

    def previous_stock_day(self, day: str | None = None) -> str | None:
        day = str(day or self.day or "")[:10]
        if len(day) != 10:
            return None
        cached = getattr(self, "_prev_day_cache", None)
        if isinstance(cached, tuple) and cached[0] == day and cached[1]:
            return cached[1]
        fail_until = float(getattr(self, "_prev_day_fail_until", 0.0) or 0.0)
        if time.time() < fail_until:
            stamp = pd.Timestamp(day) - pd.Timedelta(days=1)
            while int(stamp.weekday()) >= 5:
                stamp -= pd.Timedelta(days=1)
            return str(stamp.date())
        try:
            plan = ss.session_schedule(pd.Timestamp(day) - pd.Timedelta(days=10), pd.Timestamp(day))
            earlier = sorted({str(pd.Timestamp(d).date()) for d in plan if str(pd.Timestamp(d).date()) < day})
            if earlier:
                self._prev_day_cache = (day, earlier[-1])
                self._prev_day_fail_until = 0.0
                return earlier[-1]
        except Exception:  # noqa: BLE001
            fails = int(getattr(self, "_prev_day_fails", 0) or 0) + 1
            self._prev_day_fails = fails
            self._prev_day_fail_until = time.time() + min(300.0, 2.0 ** min(fails, 8))
        stamp = pd.Timestamp(day) - pd.Timedelta(days=1)
        while int(stamp.weekday()) >= 5:
            stamp -= pd.Timedelta(days=1)
        return str(stamp.date())

    def _overnight_start_ns(self) -> int | None:
        if not self.bounds:
            return None
        start = self.bounds[0] - NIGHT
        return int(pd.Timestamp(start).tz_convert("UTC").value)

    def _carry_previous_dark_if_before_open(self) -> int:
        """20:00 换日后、下一常规开盘前，继续显示上一交易日暗池，并标出盘后/夜盘。"""
        if self.replay_history or not self.day or not self.bounds:
            return 0
        now = pd.Timestamp.now(tz=ad.NY)
        if now >= self.bounds[0]:
            return 0
        prev = self.previous_stock_day(self.day)
        if not prev:
            return 0
        if self._dark_carry_day == prev:  # 已经接上了，不用每轮重读整份文件
            return 0
        loaded = self.load_dark_sidecar(prev)
        if loaded == 0 and self.archive:
            try:
                self.reconcile("dark", prev, self.bounds_for_day(prev))
            except Exception:  # noqa: BLE001
                pass
        cutoff = self._overnight_start_ns()
        tagged = 0
        for row in self.dark.all():
            try:
                ns = int(row.get("ns") or 0)
            except (TypeError, ValueError):
                continue
            if cutoff is not None and ns < cutoff:
                row["carry_from"] = prev
                tagged += 1
        if tagged:
            self._dark_carry_day = prev
            self.dark_sync = f"显示上一交易日 {prev}，盘后/夜盘单独标注"
        return tagged

    def _drop_dark_carry_if_open(self) -> int:
        if not self._dark_carry_day or not self.bounds:
            return 0
        if pd.Timestamp.now(tz=ad.NY) < self.bounds[0]:
            return 0
        cutoff = self._overnight_start_ns()
        carry = self._dark_carry_day

        def stale(row):
            if row.get("carry_from") == carry:
                return True
            if cutoff is None:
                return False
            try:
                return int(row.get("ns") or 0) < cutoff
            except (TypeError, ValueError):
                return False

        dropped = self.dark.drop_matching(stale)
        self.colorless = [r for r in self.colorless if not stale(r)]
        self._dark_carry_day = None
        if self.dark_sync and "上一交易日" in str(self.dark_sync):
            self.dark_sync = None
        return dropped

    def dark_ready_text(self) -> str:
        names = self.snapshot_names()[0]
        missing = [s for s in names if s not in self.dark_done]
        if not missing:
            return ""
        parts = []
        for symbol in missing:
            why = self._dark_backfill_error.get(symbol) or "回补中"
            parts.append(f"{symbol}({why})")
        return f"{len(self.dark_done)}/{len(names)} 缺 " + ",".join(parts)

    def load_dark_sidecar(self, day: str | None = None) -> int:
        """Restore ≥$1M dark-pool prints from the local session sidecar after restart."""
        path = self.dark_sidecar_path(day)
        if path is None:
            return 0
        found = []
        rows = []
        try:
            from quant_lab.live_record_io import load_sidecar
            rows = load_sidecar(path)
        except PermissionError:
            try:
                from quant_lab.live_record_io import load_sidecar
                rows = load_sidecar(path)
            except Exception:
                return 0
        except Exception:
            rows = []
            if path.is_file():
                try:
                    from quant_lab.live_record_io import shared_read_text
                    text = shared_read_text(path)
                except Exception:
                    return 0
                for line in text.splitlines():
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        row = json.loads(line)
                    except Exception:
                        continue
                    if isinstance(row, dict):
                        rows.append(row)
        if not rows:
            return 0
        for row in rows:
            if not isinstance(row, dict):
                continue
            ticker, ns, price, size = row.get("ticker"), row.get("ns"), row.get("price"), row.get("size")
            if not ticker or ns is None or price is None or size is None:
                continue
            money = float(row.get("money") or float(price) * float(size))
            if money < DARK_BIG:
                continue
            trade_id, exchange = tape_trade_id(row.get("trade_id")), str(row.get("exchange") or "")
            key = dark_print_key(ticker, ns, price, size, exchange, trade_id)
            restored = {
                "carry_from": row.get("carry_from") or (str(day)[:10] if day and str(day)[:10] != str(self.day or "")[:10] else None),
                "ns": int(ns),
                "time": row.get("time") or "",
                "ticker": str(ticker),
                "price": float(price),
                "size": float(size),
                "money": money,
                "when": row.get("when") or "",
                "side": row.get("side") or "unk",
                "at": pd.Timestamp(int(ns), tz="UTC").tz_convert(ad.NY),
                "q": row.get("q") or ([row.get("bid"), row.get("ask")] if row.get("bid") is not None and row.get("ask") is not None else None),
                "prev": row.get("prev"),
                "prev_ns": row.get("prev_ns"),
                "tick_side": row.get("tick_side"),
                "quote_source": row.get("quote_source"),
                "quote_ts": row.get("quote_ts"),
                "quote_age_s": row.get("quote_age_s"),
                "close_ref": row.get("close_ref"),
                "last_tick_dir": row.get("last_tick_dir"),
                "dir_source": row.get("dir_source"),
                "dir_confidence": row.get("dir_confidence"),
                "ultra": bool(row.get("ultra")),
                "conditions": list(row.get("conditions") or []),
                "exchange": exchange,
                "trade_id": trade_id,
            }
            found.append((key, restored))
        fresh = self.dark.add(dedupe_found(found))
        self.colorless += [r for r in fresh if r.get("side") == "unk"]
        if fresh:
            self.refresh_dark_prev()
        return len(fresh)

    def merge_dark_sidecar_evidence(self, day: str | None = None) -> int:
        """Pull resolved quote/prev/side from the on-disk sidecar into the live book."""
        path = self.dark_sidecar_path(day or self.day)
        if path is None:
            return 0
        try:
            from quant_lab.live_record_io import load_sidecar
            rows = load_sidecar(path)
        except Exception:
            return 0
        by_id: dict[tuple[str, str], dict] = {}
        by_comp: dict[tuple, dict] = {}
        for stored in self.dark.all():
            ticker = str(stored.get("ticker") or "")
            tid = tape_trade_id(stored.get("trade_id"))
            if tid:
                by_id[(ticker, tid)] = stored
            try:
                by_comp[(ticker, int(stored.get("ns") or 0), float(stored.get("price") or 0), float(stored.get("size") or 0))] = stored
            except (TypeError, ValueError):
                continue
        n = 0
        for row in rows:
            if not isinstance(row, dict) or not is_dark_print(row):
                continue
            ticker = str(row.get("ticker") or "")
            stored = None
            tid = tape_trade_id(row.get("trade_id"))
            if tid:
                stored = by_id.get((ticker, tid))
            if stored is None:
                try:
                    stored = by_comp.get((ticker, int(row.get("ns") or 0), float(row.get("price") or 0), float(row.get("size") or 0)))
                except (TypeError, ValueError):
                    stored = None
            if stored is not None and dark_rows_match(stored, row):
                merge_dark_row(stored, row)
                dsr.apply_side_fields(stored)
                n += 1
        return n

    def persist_dark_sidecar(self, force: bool = False) -> int:
        if self.replay_history or self.dark_fallback_day or not self.day or not self.dark_dir:
            return 0
        now = time.time()
        if not force and now - getattr(self, "_dark_saved_at", 0.0) < 2:
            return 0
        day = str(self.day)[:10]
        path = self.dark_sidecar_path(day)
        if path is None:
            return 0
        self.merge_dark_sidecar_evidence(day)
        rows = []
        for r in self.dark.all():
            if r.get("carry_from"):
                continue
            if float(r.get("money") or 0) < DARK_BIG:
                continue
            rows.append({
                "ticker": r.get("ticker"),
                "ns": int(r["ns"]),
                "time": r.get("time"),
                "price": float(r["price"]),
                "size": float(r["size"]),
                "money": float(r["money"]),
                "when": r.get("when") or "",
                "side": r.get("side") or "unk",
                "q": list(r["q"]) if isinstance(r.get("q"), (list, tuple)) else r.get("q"),
                "prev": r.get("prev"),
                "prev_ns": r.get("prev_ns"),
                "tick_side": r.get("tick_side"),
                "quote_source": r.get("quote_source"),
                "quote_ts": r.get("quote_ts"),
                "quote_age_s": r.get("quote_age_s"),
                "close_ref": r.get("close_ref"),
                "last_tick_dir": r.get("last_tick_dir"),
                "dir_source": r.get("dir_source"),
                "dir_confidence": r.get("dir_confidence"),
                "ultra": bool(r.get("ultra")),
                "conditions": list(r.get("conditions") or []),
                "exchange": r.get("exchange") or "",
                "trade_id": r.get("trade_id") or "",
            })
        if not rows:
            self._dark_saved_at = now
            return 0
        path.parent.mkdir(parents=True, exist_ok=True)
        try:
            from quant_lab.live_record_io import write_day_records
            if str(self.day or "")[:10] != day:
                return 0
            write_day_records(path.parent, day, rows)
        except Exception:
            tmp = path.with_name(f"{path.name}.{os.getpid()}.{threading.get_ident()}.tmp")
            with tmp.open("w", encoding="utf-8") as fh:
                fh.write("".join(json.dumps(x, ensure_ascii=False, separators=(",", ":")) + "\n" for x in rows))
                fh.flush()
                os.fsync(fh.fileno())
            from quant_lab.live_record_io import replace_with_retry
            replace_with_retry(tmp, path)
        self._dark_saved_at = now
        self._dark_dirty = False
        return len(rows)

    def refresh_ocim01_if_files_changed(self) -> int:
        """Pick up rows another process appended to today's jsonl. Never truncates."""
        if self.replay_history or not self.ocim01_dir or not self.opt_day:
            return 0
        book = self._ocim_disk_book()
        if book is None:
            return 0
        from quant_lab.live_record_io import day_fingerprint

        fingerprint = day_fingerprint(self.ocim01_dir, self.opt_day)
        if fingerprint == getattr(self, "_ocim01_seen_fingerprint", None):
            return 0
        book._index_ready_day = None
        book.rebuild_index()
        loaded = book.load_large_from_index()
        self._ocim01_loaded_day = None
        restored = 0
        if not self.replay_history:
            restored = self.restore_option_prints_from_ocim01()
        self._ocim01_seen_fingerprint = fingerprint
        return max(loaded, restored)

    def refresh_dark_if_files_changed(self) -> int:
        """Pick up dark-pool rows another process appended, including hourly shards.

        After 20:00 the window has already rolled to the next session day, so the
        previous day's shards are re-read as well. Merge only.
        """
        if not self.dark_dir or not self.day:
            return 0
        from quant_lab.live_record_io import day_fingerprint

        days = [str(self.day)[:10]]
        # Previous-day rows are display-only, and only before the next regular open.
        if self.bounds and pd.Timestamp.now(tz=ad.NY) < self.bounds[0]:
            prev = self.previous_stock_day(self.day)
            if prev:
                days.append(prev)
        seen = getattr(self, "_dark_sidecar_seen", None)
        if not isinstance(seen, dict):
            seen = {}
        loaded = 0
        for day in days:
            fingerprint = day_fingerprint(self.dark_dir, day)
            if fingerprint == seen.get(day):
                continue
            loaded += int(self.load_dark_sidecar(day) or 0)
            seen[day] = fingerprint
        self._dark_sidecar_seen = seen
        return loaded

    def persist_sidecars(self, force: bool = False) -> None:
        """Background JSONL writer. Never called from the /data request path."""
        with self._persist_lock:
            try:
                self.persist_nbbo_sidecar(force=force)
            except Exception:
                pass
            try:
                self.refresh_ocim01_if_files_changed()
            except Exception:
                pass
            try:
                self.refresh_dark_if_files_changed()
            except Exception:
                pass
            try:
                self.persist_ocim01_sidecar(force=force)
            except Exception:
                pass
            try:
                from quant_lab.live_record_io import day_fingerprint
                if self.ocim01_dir and self.opt_day:
                    self._ocim01_seen_fingerprint = day_fingerprint(self.ocim01_dir, self.opt_day)
            except Exception:
                pass
            try:
                self.persist_dark_sidecar(force=force)
            except Exception:
                pass
            try:
                from quant_lab.live_record_io import sweep_finished_shards
                for folder in (self.ocim01_dir, self.nbbo_dir, self.dark_dir):
                    if folder:
                        sweep_finished_shards(folder)
            except Exception:
                pass

    def poll_dark(self, back: int) -> None:
        now, bound_end = pd.Timestamp.now(tz=ad.NY), self.bounds[1] + AFTER
        fetch_end = min(now + pd.Timedelta(seconds=30), bound_end)
        try:
            from quant_lab.alpaca_tier import is_free, sip_history_end
            if is_free():
                fetch_end = min(fetch_end, pd.Timestamp(sip_history_end(fetch_end)).tz_convert(ad.NY))
        except Exception:
            pass
        session_start = self.bounds[0] - NIGHT
        overlap = pd.Timedelta(seconds=OVERLAP)
        names = self.snapshot_names()[0]
        failed: list[str] = []

        def one(symbol: str) -> None:
            origin = self._dark_poll_origin.get(symbol)
            if origin is None:
                # Free-tier fetch_end is ~16 minutes behind now. Anchor the first
                # window on the capped end so start stays <= the end actually fetched.
                anchor = min(now, fetch_end)
                origin = max(session_start, anchor - pd.Timedelta(seconds=int(back)))
                self._dark_poll_origin[symbol] = origin
            cursor = self._dark_poll_cursor.get(symbol)
            start = max(session_start, (cursor - overlap) if cursor is not None else origin)
            if start >= fetch_end:
                return
            try:
                fetched_end = self.dark_trades([symbol], start, fetch_end) or fetch_end
            except Exception as exc:  # noqa: BLE001
                failed.append(symbol)
                self._dark_backfill_error[symbol] = ss.fetch_error(exc)
                print(f"dark poll {symbol}: {ss.fetch_error(exc)}", flush=True)
                return
            # Advance only to the capped end actually requested, never to wall-clock now.
            self._dark_poll_cursor[symbol] = pd.Timestamp(fetched_end)
            self._dark_backfill_error.pop(symbol, None)

        if names:
            list(dark_fetch_pool().map(one, names))
        if failed and names and len(failed) == len(names):
            raise RuntimeError("dark poll failed for all symbols")

    def backfill_dark(self, symbol: str) -> None:
        if not symbol or symbol in self.dark_done:
            return
        session_start = self.bounds[0] - NIGHT
        start = max(session_start, self._dark_backfill_from.get(symbol) or session_start)
        end = min(pd.Timestamp.now(tz=ad.NY), self.bounds[1] + AFTER)
        session_end = end
        try:
            from quant_lab.alpaca_tier import is_free, sip_history_end
            if is_free():
                end = min(end, pd.Timestamp(sip_history_end(end)).tz_convert(ad.NY))
        except Exception:
            pass
        try:
            self.dark_trades([symbol], start, end, track_backfill=True)
        except Exception as exc:  # noqa: BLE001
            self._dark_backfill_error[symbol] = ss.fetch_error(exc)
            print(f"dark backfill {symbol}: {ss.fetch_error(exc)}", flush=True)
            return
        # Free tier can only read SIP up to the delay cap. Mark that delayed
        # catch-up done so the page does not stay on "回补中"; poll_dark keeps
        # advancing as newer prints age past 15 minutes.
        self.dark_done.add(symbol)
        self._dark_backfill_from.pop(symbol, None)
        self._dark_backfill_error.pop(symbol, None)

    # ---------- 和存档对账 ----------
    def listed_archive_days(self, box: str) -> list[str]:
        days: list[str] = []
        if self.archive_list:
            try:
                days.extend(str(d)[:10] for d in (self.archive_list(box) or []) if d)
            except Exception:  # noqa: BLE001
                pass
        return sorted({d for d in days if len(d) == 10}, reverse=True)

    def archive_candidates(self, box: str, preferred: str | None) -> list[str]:
        out: list[str] = []
        if preferred:
            out.append(str(preferred)[:10])
        out.extend(self.listed_archive_days(box))
        if preferred:
            base = pd.Timestamp(preferred)
            out.extend(str((base - pd.Timedelta(days=i)).date()) for i in range(1, 12))
        return list(dict.fromkeys(d for d in out if d))

    def bounds_for_day(self, day: str):
        try:
            plan = ss.session_schedule(pd.Timestamp(day) - pd.Timedelta(days=6), pd.Timestamp(day) + pd.Timedelta(days=2))
            for d, bounds in plan.items():
                if str(pd.Timestamp(d).date()) == str(day)[:10]:
                    return bounds
        except Exception:  # noqa: BLE001
            pass
        return (pd.Timestamp(f"{day} 09:30", tz=ad.NY), pd.Timestamp(f"{day} 16:00", tz=ad.NY))

    def reconcile(self, kind: str, day: str | None = None, bounds=None) -> None:
        """收盘后私库有了当天存档：方向以存档为准，窗口缺的补上。盘中先用 GitHub 录到的报价。"""
        book, day = (self.options, day or self.opt_day) if kind == "option" else (self.dark, day or self.day)
        use_bounds = bounds if bounds is not None else (self.opt_bounds if kind == "option" else self.bounds)
        raw = self.archive("option_trades" if kind == "option" else "darkpool_trades", day) if self.archive and day else None
        if raw is None:
            if kind == "option":
                if day and str(day)[:10] != str(self.opt_day or "")[:10]:
                    self.load_nbbo_sidecar(day)
                self.apply_persisted_nbbo()
            return
        d, mine = pd.read_csv(BytesIO(raw)), defaultdict(list)
        for r in book.all():
            symbol = r.get("symbol", r["ticker"])
            stamped = stamp(r["ns"])
            mine[(symbol, stamped, r["price"], int(r["size"]))].append(r)
            # Archive times are HH:MM:SS. Local stamps include milliseconds.
            short = (symbol, stamped[:8], r["price"], int(r["size"]))
            if short[1] != stamped:
                mine[short].append(r)
        rows, added = 0, 0
        for x in d.to_dict("records"):
            at = pd.Timestamp(f"{day} {x['时间']}", tz=ad.NY)
            if kind == "option":
                if x["代码"] not in self.snapshot_names()[1]:
                    continue
                codes_val = x["条件码"] if isinstance(x.get("条件码"), str) else ""
                got = self.option_trade({"symbol": x["合约"], "premium": float(x["成交额"]), "size": x["张数"], "price": float(x["价格"]), "multi": x["组合单"] == "是", "time": at.isoformat(),
                                         "codes": codes_val, "how": x["成交方式"] if isinstance(x.get("成交方式"), str) else ""})
                key = (x["合约"], x["时间"], float(x["价格"]), int(x["张数"]))
            else:
                night = x["时段"] == "夜盘"
                if night:  # 夜盘从前一晚（可能隔着周末）算起
                    start = (use_bounds[0] - NIGHT) if use_bounds else pd.Timestamp(f"{day} 20:00", tz=ad.NY) - pd.Timedelta(days=1)
                    at = pd.Timestamp(f"{start.date()} {x['时间']}", tz=ad.NY)
                    at += pd.Timedelta(days=1) if at < start else pd.Timedelta(0)
                money = float(x["价格"]) * float(x["股数"])
                if x["代码"] not in self.snapshot_names()[0] or x["作废"] == "是" or money < DARK_BIG:
                    continue
                ns = sides.trade_ns(at)
                key = (x["代码"], x["时间"], float(x["价格"]), int(x["股数"]))
                got = dark_print_key(x["代码"], ns, float(x["价格"]), float(x["股数"]), x.get("交易所") or x.get("exchange") or "", x.get("成交编号") or x.get("trade_id") or ""), {
                    "ns": ns, "time": x["时间"][:8], "ticker": x["代码"], "price": float(x["价格"]), "size": float(x["股数"]), "money": money,
                    "when": "" if x["时段"] == "盘中" else x["时段"], "side": "unk", "ultra": ultra("dark", x["代码"], money),
                    "exchange": str(x.get("交易所") or x.get("exchange") or ""),
                    "trade_id": tape_trade_id(x.get("成交编号") or x.get("trade_id"))}
            if got is None:
                continue
            rows += 1
            matched = mine[key]
            if not matched and kind == "option":
                matched = mine[(key[0], str(key[1])[:8], key[2], key[3])]
            if matched:
                row = matched.pop()
                for bucket in mine.values():
                    if row in bucket:
                        bucket.remove(row)
            else:
                fresh = book.add([got])
                added += len(fresh)
                row = fresh[0] if fresh else got[1]
            if verdict := WORDS.get(x["推断方向"]):
                row["side"] = verdict
                if kind == "dark" and verdict in ("bull", "bear"):
                    # 私库存档的推断方向是 Lee-Ready（中间价 → 上一笔涨跌）；窗口自己没有上一笔价时作 tick 兜底
                    row["tick_side"] = verdict
            if kind == "dark":
                src = x.get("方向来源")
                if isinstance(src, str) and src.strip():
                    row["dir_source"] = src.strip()
                    if src.strip() in ("NBBO", "HIST_NBBO"):
                        row["quote_source"] = src.strip()
            if pd.notna(x.get("买价")) and pd.notna(x.get("卖价")):
                q_ns = None
                if kind == "option":
                    qt_raw = x.get("报价时间")
                    ql_raw = x.get("报价延迟ms")
                    if qt_raw is not None and pd.notna(qt_raw) and str(qt_raw).strip() != "":
                        raw = str(qt_raw).strip()
                        try:
                            stamp_at = pd.Timestamp(raw)
                            if stamp_at.tzinfo is None and (" " in raw or "T" in raw):
                                stamp_at = pd.Timestamp(raw, tz=ad.NY)
                            elif stamp_at.tzinfo is None:
                                stamp_at = pd.Timestamp(f"{day} {raw}", tz=ad.NY)
                            q_ns = sides.trade_ns(stamp_at)
                        except Exception:
                            q_ns = None
                    elif ql_raw is not None and pd.notna(ql_raw) and str(ql_raw).strip() != "":
                        try:
                            # option_trades_store.py 中正数表示报价晚于成交（quote_ns - trade_ns）
                            q_ns = row["ns"] + int(round(float(ql_raw) * 1_000_000))
                        except Exception:
                            q_ns = None
                    archive_q = [float(x["买价"]), float(x["卖价"]), q_ns]
                    if q_ns is not None and q_ns <= int(row["ns"]):
                        row["q"] = archive_q
                    elif causal_quote_ready(row.get("q"), row.get("ns")):
                        pass  # 存档缺报价时间时，保留窗口已经记下的因果报价
                    else:
                        recovered = self.quote(row["symbol"], row["ns"], row["price"], row["size"])
                        row["q"] = recovered if recovered else archive_q
                else:
                    row["q"] = [float(x["买价"]), float(x["卖价"])]
            if kind == "option":
                row["how"] = row["how"] or got[1]["how"]
                row["codes"] = row.get("codes") or got[1].get("codes", "")
                if pd.notna(x.get("当日总量")) and x["合约"] not in self.volume:
                    try:
                        self.volume[x["合约"]] = float(x["当日总量"])
                    except Exception:
                        pass
        if kind == "dark":
            self.refresh_dark_prev()
        if kind == "option":
            if day and str(day)[:10] != str(self.opt_day or "")[:10]:
                self.load_nbbo_sidecar(day)
            self.apply_persisted_nbbo()
            self.hydrate_ocim01_quotes()
        book.changed += 1
        extra = sum(map(len, mine.values()))
        text = f"和私库一致 {rows} 笔{f'（刚补 {added} 笔）' if added else ''}" if not extra else f"私库 {rows} 笔，窗口多 {extra} 笔"
        if kind == "option":
            self.option_sync = text
        else:
            self.dark_sync = text

    def startup_reconcile(self) -> None:
        """One reconcile at startup, including when the session is closed.

        Closed loops otherwise sleep, and an empty ocim01 folder then leaves
        options at 0. nbbo large-order files rebuild the displayed prints.
        """
        try:
            self.restore_option_prints_from_nbbo(self.opt_day)
        except Exception:
            pass
        try:
            self.sync()
            self.fallback_closed()
        except Exception:
            pass
        try:
            self.combine()
        except Exception:
            pass
        try:
            self.persist_reconciled()
        except Exception:
            pass

    def persist_reconciled(self) -> None:
        """Write prints recovered from the private archive so a restart keeps the afternoon."""
        prev = self.replay_history
        self.replay_history = False
        try:
            self.persist_nbbo_sidecar(force=True)
            self.persist_dark_sidecar(force=True)
        finally:
            self.replay_history = prev

    def sync(self) -> None:
        self.reconcile("option")
        self.reconcile("dark")
        if not self.oi and self.archive and (raw := self.archive("option_oi", "history")):
            h = pd.read_csv(BytesIO(raw))
            h = h[(h["OI日期"] < self.opt_day) & (h["OI日期"] >= str((pd.Timestamp(self.opt_day) - pd.Timedelta(days=6)).date()))]
            self.oi = h.sort_values("OI日期").groupby("合约")["OI"].last().to_dict()

    def adopt_live_option_session(self) -> None:
        """Once today's live session is active, drop a prior-day archive fallback."""
        today = str(self.opt_day or "")[:10]
        fallback = str(self.option_fallback_day or "")[:10]
        if not fallback:
            return
        if fallback == today:
            self.option_fallback_day = None
            return
        if not (self.option_live() or (self.options.rows and today and today == str(self.day or today)[:10])):
            return
        with self._fallback_lock:
            if not self.option_fallback_day:
                return
            self.options = Book()
            self.orders, self.tickets, self.cache = [], {}, {}
            self.made = (-1, 0.0, -1)
            self._combined_row_ids = set()
            self._orders_by_sym = defaultdict(list)
            self._order_rev = {}
            self._slim_option_cache = {}
            self._option_total_cache = None
            self.option_fallback_day = None
            if self.option_sync and "显示最近交易日" in str(self.option_sync):
                self.option_sync = None
            self.known.clear()
            self.restore_option_prints_from_ocim01()
            self.apply_persisted_nbbo()
            self.hydrate_ocim01_quotes()

    def fallback_closed(self) -> None:
        """期权休市才用最近一个有存档的交易日填表。盘中不回退到上一交易日。"""
        if not self.archive:
            return
        self.adopt_live_option_session()
        if not self.options.rows:
            days = self.archive_candidates("option_trades", self.opt_day)
            if self.option_live():
                days = [d for d in days if str(d)[:10] == str(self.opt_day or "")[:10]]
            for day in days:
                before = len(self.options.rows)
                self.reconcile("option", day, self.bounds_for_day(day) if day != self.opt_day else self.opt_bounds)
                if self.options.rows:
                    self.option_fallback_day = None if day == self.opt_day else day
                    if day != self.opt_day:
                        self.option_sync = (self.option_sync or "") + f"；显示最近交易日 {day}"
                    break
                if before:
                    break
        if not self.dark.rows:
            days = self.archive_candidates("darkpool_trades", self.day)
            if self.active():
                days = [d for d in days if str(d)[:10] == str(self.day or "")[:10]]
            for day in days:
                self.reconcile("dark", day, self.bounds_for_day(day) if day != self.day else self.bounds)
                if self.dark.rows:
                    self.dark_fallback_day = None if day == self.day else day
                    if day != self.day:
                        self.dark_sync = (self.dark_sync or "") + f"；显示最近交易日 {day}"
                    break

    def use_recorded(self) -> None:
        """盘中：GitHub 录到的方向和 Discord、私库用的是同一份，有就以它为准。"""
        if not self.option_sync:
            try:
                got = (self.snapshots or sides.load)(self.opt_day) or {}
            except Exception:
                got = {}
            if got.get("quotes"):
                self.recorded = got.get("quotes") or {}
                self.recorded_meta = index_recorded_meta(got.get("meta"))
        for r in self.options.all():
            if sides.key(r["symbol"], r["ns"], r["price"], r["size"]) in self.recorded:
                self.judge(r)
        self.options.changed += 1

    # ---------- 大盘和现价 ----------
    def refresh_index(self) -> None:
        from quant_lab.alpaca_tier import iex_cap, stock_feed
        names = iex_cap(list(TOP)) if stock_feed() == "iex" else list(TOP)
        got = ad._get(f"{ad.BASE}/snapshots", {"symbols": ",".join(names), "feed": stock_feed()}, lm.session())
        rows = []
        for s in TOP:
            x = got.get(s) or {}
            bar, before = x.get("dailyBar") or {}, x.get("prevDailyBar") or {}
            if not bar or not before:
                continue
            # 夜盘和盘前：日线还是上一个交易日的，就和它的收盘比
            old = str(pd.Timestamp(bar["t"]).tz_convert(ad.NY).date()) < self.day
            price = ((x.get("latestTrade") or {}).get("p") if self.active() else None) or bar["c"]
            iex = (getattr(self, "_iex_last", {}) or {}).get(s) or {}
            if self.active() and iex.get("p") is not None:
                price = float(iex["p"])
            rows.append({"ticker": s, "price": price, "chg": price / (bar if old else before)["c"] - 1})
        self.index = rows

    def refresh_paths(self) -> None:
        names = list(dict.fromkeys(lm.INDEX_PROXY.get(t, (t, 1))[0] for t in self.snapshot_names()[1]))
        end = min(pd.Timestamp.now(tz=ad.NY), self.opt_bounds[1])
        if end <= self.opt_bounds[0]:
            return
        got = ad.bars(names, self.opt_bounds[0], end, timeframe="1Min", adjustment="raw", session=lm.session())
        self.paths |= {s: d["Close"] for s, d in got.items() if len(d)}
        for t, (proxy, _) in lm.INDEX_PROXY.items():
            if t not in self.ratio and proxy in self.paths:
                self.ratio[t] = lm.index_ratio(t, self.opt_day, float(self.paths[proxy].iloc[-1]))

    # ---------- 运行 ----------
    def guard(self, name: str, fn, *args) -> bool:
        try:
            fn(*args)
        except Exception as exc:  # 一个环节失败，保留旧数据，下一轮再试
            word = ss.fetch_error(exc)
            if self.err.get(name) != word:
                print(f"{pd.Timestamp.now(tz=ad.NY):%m-%d %H:%M} {name}：{word}", file=sys.stderr, flush=True)
            self.err[name] = word
            self.health.note_guard(name, ok=False, error=word)
            return False
        self.ok[name] = time.time()
        self.err.pop(name, None)
        self.health.note_guard(name, ok=True)
        return True

    def session_days(self, now: pd.Timestamp):
        """(股票交易日, 期权交易日)，各为 (日期, 开收盘)。股票前一晚 20:00 就换到下一个交易日，期权要到开盘才换。"""
        plan = ss.session_schedule(now - pd.Timedelta(days=10), now + pd.Timedelta(days=4))
        stock = max(d for d, b in plan.items() if b[0] - NIGHT <= now)
        option = max(d for d, b in plan.items() if b[0] <= now)
        return (str(stock.date()), plan[stock]), (str(option.date()), plan[option])

    def prepare(self) -> None:
        stock, option = self.session_days(pd.Timestamp.now(tz=ad.NY))
        if stock[0] != self.day:
            if self.day and self.dark_dir and not self.replay_history:
                try:
                    self.persist_dark_sidecar(force=True)
                except Exception:  # noqa: BLE001
                    pass
            self.reset_stock(*stock)
        else:
            self._drop_dark_carry_if_open()
            self._carry_previous_dark_if_before_open()
        if option[0] != self.opt_day:
            if self.opt_day:
                self.persist_nbbo_sidecar(force=True)
            self.reset_option(*option)
        if not self.multi and (self.active() or self.option_live() or not self.how):
            if self.active() or self.option_live() or not getattr(self, "_conditions_loaded", False):
                self.how = {k: str(v) for k, v in ad._get(f"{of.BASE}/meta/conditions/trade", {}, lm.session()).items()}
                self.multi, self.void = of.condition_sets(self.how)
                self._conditions_loaded = True

    def active(self) -> bool:
        """股票在交易（含夜盘、盘前、盘后）。"""
        return bool(self.bounds) and self.bounds[0] - NIGHT <= pd.Timestamp.now(tz=ad.NY) < self.bounds[1] + AFTER + pd.Timedelta(minutes=1)

    def _on_iex_trade(self, trade: dict) -> None:
        """IEX prints reach the page health counters. Dark-pool SIP history stays delayed."""
        try:
            self.health.note_messages(STREAM_SIP_EQUITY, 1)
        except Exception:
            pass
        symbol = str((trade or {}).get("S") or (trade or {}).get("symbol") or "")
        if symbol:
            self._iex_last = getattr(self, "_iex_last", {})
            self._iex_last[symbol] = trade

    def option_live(self) -> bool:
        return bool(self.opt_bounds) and pd.Timestamp.now(tz=ad.NY) < self.opt_bounds[1] + of.LATE + pd.Timedelta(minutes=2)

    def _seconds_until_session(self) -> float:
        """Sleep until the next equity/option open, but wake at least every 60s near the open."""
        now = pd.Timestamp.now(tz=ad.NY)
        candidates = []
        if self.bounds:
            candidates.append(self.bounds[0] - NIGHT)
        if self.opt_bounds:
            candidates.append(self.opt_bounds[0])
        future = [t for t in candidates if t > now]
        if not future:
            return 60.0
        wait = (min(future) - now).total_seconds()
        return float(min(900.0, max(5.0, wait)))

    def start(self, stop: threading.Event) -> None:
        ready = threading.Event()

        def loop(name, every, fn, idle=60.0):
            def run():
                ready.wait()
                n = 0
                while not stop.is_set():
                    t0 = time.time()
                    closed = not self.active() and not self.option_live()
                    if closed and name not in {"准备"}:
                        stream = getattr(self, "iex_stream", None)
                        if stream is not None:
                            try:
                                stream.stop()
                            except Exception:
                                pass
                        stop.wait(self._seconds_until_session())
                        continue
                    self.guard(name, fn, n)
                    n += 1
                    if closed:
                        gap = self._seconds_until_session()
                    else:
                        gap = every if self.active() or name in self.err else idle
                    stop.wait(max(0.1, gap - (time.time() - t0)))
            threading.Thread(target=run, daemon=True).start()

        pools = {k: ThreadPoolExecutor(v) for k, v in {"opt": 10, "quote": 8, "chain": 4, "dark": 4, "color": 6}.items()}
        chain_day = [None]  # 收盘后名单完整读过一次就不再读

        def prepare(n):
            self.prepare()
            ready.set()

        def chains(n):
            live, day = self.option_live(), self.opt_day
            if live or chain_day[0] != day:
                list(pools["chain"].map(self.scan_chain, list(self.snapshot_names()[2])))
                chain_day[0] = None if live else day

        def options(n):
            # Free-tier price paths may be empty or delayed; option polling must not wait on them.
            self.poll_options(pools["opt"], WIDE if n % 10 == 0 else OVERLAP)

        def quotes(n):
            engine = getattr(self, "quote_engine", None)
            ws_live = bool(engine is not None and engine.stream.connected)
            if engine is not None and self.option_live():
                engine.rotate_and_sync()
            if self.option_live() and ws_live:
                names = engine.allocator.current()
                self.health.set_subscribed(
                    STREAM_OPRA_QUOTES, len(names),
                    budget=engine.allocator.budget, poll_budget=POLL_TOP,
                )
                self.health.set_subscribed(STREAM_OPRA_TRADES, max(len(self.premium), int(engine.stream.trades_seen > 0)))
                try:
                    self.health.streams[STREAM_OPRA_QUOTES].transport = "websocket"
                    self.health.streams[STREAM_OPRA_TRADES].transport = "websocket"
                except Exception:
                    pass
                return
            if self.option_live():
                extra = [r["symbol"] for r in self.options.all()]
                spots = {t: float(p.iloc[-1]) for t, p in (self.paths or {}).items() if len(p)}
                quote_budget = POLL_TOP
                try:
                    from quant_lab.alpaca_tier import is_free
                    if is_free():
                        quote_budget = 40
                except Exception:
                    pass
                names = nbbo.select_quote_contracts(
                    self.traded,
                    extra=extra,
                    watch=self.quote_watch,
                    prewarmed=self.prewarmed,
                    root_of=self.snapshot_names()[2],
                    budget=quote_budget,
                    per_ticker=nbbo.PER_TICKER_RESERVE,
                    spx_cap=nbbo.SPX_POLL_CAP,
                    hot=self.quote_lru.hot_symbols(),
                    leaps=self.prewarmed_leaps,
                    last_seen=self.quote_lru.last_seen,
                    last_trade=self.quote_lru.last_trade,
                    day=self.opt_day,
                    spots=spots,
                )
                self.health.set_subscribed(
                    STREAM_OPRA_QUOTES, len(names),
                    budget=nbbo.QUOTE_WS_BUDGET, poll_budget=POLL_TOP,
                )
                self.health.set_subscribed(STREAM_OPRA_TRADES, len(self.premium))
                list(pools["quote"].map(self.snap, [names[i:i + 100] for i in range(0, len(names), 100)]))

        def dark(n):
            self.health.set_subscribed(STREAM_SIP_EQUITY, len(self.snapshot_names()[0]))
            stream = getattr(self, "iex_stream", None)
            if stream is not None:
                try:
                    if self.active():
                        stream.set_symbols(self.snapshot_names()[0])
                        stream.start()
                    else:
                        stream.stop()
                except Exception:
                    pass
            self.poll_dark(WIDE if n % 10 == 0 else OVERLAP)

        def history(n):
            todo = [s for s in self.snapshot_names()[0] if s not in self.dark_done]
            list(pools["dark"].map(self.backfill_dark, todo))

        def recorded(n):
            if not self.option_sync:
                self.use_recorded()

        def archived(n):
            self.sync()
            self.fallback_closed()

        def first():
            while not stop.is_set() and not self.guard("准备", prepare, 0):
                stop.wait(5)
            if not stop.is_set():
                self.startup_reconcile()
        threading.Thread(target=first, daemon=True).start()
        loop("准备", 20, prepare, 20)
        loop("大盘", STEP, lambda n: self.refresh_index())
        loop("现价", 60, lambda n: self.refresh_paths() if self.option_live() or not self.paths else None)
        loop("合约名单", 15, chains, 600)
        loop("期权", STEP, options, 30)
        if getattr(self, "quote_engine", None) is not None and not self.replay_history:
            try:
                self.quote_engine.start()
            except Exception:
                pass
        try:
            from quant_lab.alpaca_tier import is_free
            if is_free() and not self.replay_history:
                from quant_lab.iex_live_stream import IexLiveStream
                self.iex_stream = IexLiveStream(on_trade=self._on_iex_trade)
                self.iex_stream.set_symbols(self.snapshot_names()[0])
                if self.active():
                    self.iex_stream.start()
        except Exception:
            self.iex_stream = None
        quote_every = 1
        try:
            from quant_lab.alpaca_tier import is_free
            if is_free():
                quote_every = 8
        except Exception:
            pass
        loop("报价", quote_every, quotes)
        loop("链上报价", 2, lambda n: self.prewarm_chain())
        loop("暗池", STEP, dark, 600)
        loop("暗池补数", 5, history)

        def persist_loop():
            ready.wait()
            while not stop.is_set():
                self.persist_sidecars()
                stop.wait(2.0)
        threading.Thread(target=persist_loop, daemon=True).start()
        loop("暗池颜色", 1, lambda n: self.color_dark(pools["color"]))
        loop("暗池方向", 1, lambda n: self.resolve_dark_dirs(pools["color"]))
        loop("方向补录", 300, recorded, 1800)
        loop("私库对账", 600, archived, 600)

    def quote_coverage(self) -> dict:
        from quant_lab.quote_coverage import coverage_from_tape
        return coverage_from_tape(self)

    def feed_status_text(self) -> str:
        try:
            from quant_lab.alpaca_tier import status as tier_status
            tier = tier_status()
            if tier.get("free_tier"):
                base = "免费档 / 延迟行情（股票 IEX，期权 indicative，SIP 仅 15 分钟前）"
            else:
                base = ""
        except Exception:
            base = ""
        if not getattr(self, "_option_index_ok", True):
            return (base + " · " if base else "") + "期权索引没读上，正在重试"
        engine = getattr(self, "quote_engine", None)
        stream = getattr(engine, "stream", None) if engine is not None else None
        err = str(getattr(stream, "last_error", "") or "")
        if getattr(stream, "entitlement_blocked", False) or "409" in err or "insufficient" in err.lower():
            msg = "OPRA 权限不足（409），已停止热重连，改用 REST"
            return (base + " · " + msg) if base else msg
        try:
            from quant_lab.alpaca_rate_budget import status_snapshot
            snap = status_snapshot()
            if int(snap.get("http_429") or 0) > 0 and time.time() - float(snap.get("last_429_at") or 0) < 120:
                msg = "Alpaca 限流（429），已按免费档减速"
                return (base + " · " + msg) if base else msg
        except Exception:
            pass
        return base

    def stream_health(self, crypto: dict | None = None) -> dict:
        """Read-only feed counters. Does not rebuild /data or scan recording files."""
        self.health.set_subscribed(STREAM_OPRA_TRADES, len(self.premium))
        self.health.set_subscribed(STREAM_SIP_EQUITY, len(self.snapshot_names()[0]))
        payload = self.health.snapshot(
            option_live=self.option_live(),
            equity_live=self.active(),
            crypto=crypto,
        )
        payload["option_rows"] = len(self.options.rows)
        payload["option_count"] = len(self.orders)
        payload["option_index_ok"] = bool(getattr(self, "_option_index_ok", True))
        payload["option_index_error"] = str(getattr(self, "_option_index_error", "") or "")
        payload["opt_day"] = self.opt_day
        payload["option_day"] = self.opt_day
        try:
            from quant_lab.alpaca_rate_budget import status_snapshot
            payload["rate_budget"] = status_snapshot()
            last_429 = float((payload["rate_budget"] or {}).get("last_429_at") or 0)
            payload["rate_limited"] = last_429 > 0 and (time.time() - last_429) <= 120.0
        except Exception:
            payload["rate_budget"] = {}
            payload["rate_limited"] = False
        engine = getattr(self, "quote_engine", None)
        stream = getattr(engine, "stream", None) if engine is not None else None
        last_error = str(getattr(stream, "last_error", "") or "")
        payload["opra_entitlement"] = bool(
            getattr(stream, "entitlement_blocked", False)
            or "409" in last_error
            or "insufficient" in last_error.lower()
        )
        payload["feed_status"] = self.feed_status_text()
        try:
            from quant_lab.alpaca_tier import status as tier_status
            payload["alpaca_tier"] = tier_status()
        except Exception:
            payload["alpaca_tier"] = {}
        if engine is not None:
            stats = engine.coverage_stats()
            payload.update(stats)
            streams = payload.get("streams") or {}
            quotes = streams.get(STREAM_OPRA_QUOTES)
            if isinstance(quotes, dict):
                quotes["slots_used"] = stats.get("slots_used")
                quotes["contracts_rotated"] = stats.get("contracts_rotated")
                quotes["live_quote_coverage_pct"] = stats.get("live_quote_coverage_pct")
                quotes["backfill_coverage_pct"] = stats.get("backfill_coverage_pct")
                quotes["backfill_queue"] = stats.get("backfill_queue")
                quotes["backfill_errors"] = stats.get("backfill_errors")
                quotes["option_quote_coverage"] = stats.get("option_quote_coverage")
                quotes["processing_lag_s"] = stats.get("processing_lag_s", 0.0)
                quotes["backlog_count"] = stats.get("backlog_count", 0)
                quotes["coalesced_quotes"] = stats.get("coalesced_quotes", 0)
                quotes["dropped_quotes"] = stats.get("dropped_quotes", 0)
                quotes["dropped_trades"] = stats.get("dropped_trades", 0)
                if stats.get("ws_connected"):
                    # 写对方确认过的数目，不写自己以为订了多少
                    confirmed = stats.get("quotes_confirmed")
                    quotes["subscribed"] = confirmed if confirmed is not None else stats.get("slots_used") or quotes.get("subscribed")
                    quotes["wanted"] = stats.get("quotes_wanted")
                    quotes["subscribe_rejects"] = stats.get("quote_sub_rejects")
                    quotes["budget"] = stats.get("budget") or quotes.get("budget")
            trades = streams.get(STREAM_OPRA_TRADES)
            if isinstance(trades, dict):
                trades["processing_lag_s"] = stats.get("processing_lag_s", 0.0)
                trades["backlog_count"] = stats.get("backlog_count", 0)
                trades["dropped_trades"] = stats.get("dropped_trades", 0)
        else:
            payload.setdefault("processing_lag_s", 0.0)
            payload.setdefault("backlog_count", 0)
            payload.setdefault("coalesced_quotes", 0)
            payload.setdefault("dropped_quotes", 0)
            payload.setdefault("dropped_trades", 0)
        return payload

    def state(self) -> dict:
        self.adopt_live_option_session()
        self.combine()
        now, dark = pd.Timestamp.now(tz=ad.NY), self.dark.all()
        today = date.fromisoformat(self.opt_day) if self.opt_day else date.today()

        def total(rows, contracts: bool = False):
            out: dict[str, dict] = {}
            for r in rows:
                b = out.setdefault(r["ticker"], {"ticker": r["ticker"], "n": 0, "money": 0.0, "bull": 0.0, "bear": 0.0, "pin": 0.0, "unk": 0.0, "mid": 0.0, "combo": 0.0, "ultra": 0})
                b["n"] += 1
                b["money"] += r["money"]
                side = r["side"]
                if side in ("bull", "bear", "pin", "mid", "unk", "combo"):
                    b[side] += r["money"]
                else:
                    b["unk"] += r["money"]
                b["ultra"] += r["ultra"]
            if contracts:  # 期权合计：每个标的附上金额前 3 的合约
                by: dict[str, list[dict]] = defaultdict(list)
                for r in rows:
                    by[r["ticker"]].append(r)
                for b in out.values():
                    b["top_contracts"] = top_contracts(by[b["ticker"]])
            if not contracts:  # 暗池合计：每个标的附上累计金额最大的 5 个价位
                by_dark: dict[str, list[dict]] = defaultdict(list)
                for r in rows:
                    by_dark[r["ticker"]].append(r)
                for b in out.values():
                    prints = by_dark[b["ticker"]]
                    spot = self.latest_spot(b["ticker"])
                    if spot is None and prints:
                        spot = float(max(prints, key=lambda r: r["ns"])["price"])
                    b["top_levels"] = dark_top_levels(prints, spot)
                    b["spot"] = round(spot, 2) if spot else None
            return sorted(out.values(), key=lambda b: -b["money"])

        slim_cache = self._slim_option_cache
        vol_map = self.volume
        oi_map = self.oi
        paths = self.paths
        ratio = self.ratio
        rec_meta_len = len(self.recorded_meta)
        opt_day = self.opt_day

        def pack_option(o):
            oid = id(o)
            legs = o.get("legs") or ()
            vol_oi = tuple((vol_map.get(x["symbol"]), oi_map.get(x["symbol"])) for x in legs)
            tk = o["ticker"]
            proxy = lm.INDEX_PROXY.get(tk, (tk, 1.0))[0]
            path = paths.get(proxy)
            path_sig = (len(path), ratio.get(tk)) if path is not None else (0, None)
            sig = (
                o.get("id"), o.get("side"), o.get("money"),
                o.get("repeat"), o.get("repeat_count"), o.get("repeat_label"), o.get("repeat_trend"),
                o.get("how"), o.get("reason"), o.get("ocim_direction"), o.get("ocim_reason"),
                today, vol_oi, path_sig, rec_meta_len,
            )
            cached = slim_cache.get(oid)
            if cached is not None and cached[0] == sig:
                return cached[1]
            spot = self.context(o)[0] if opt_day else None
            packed = slim_order(o, spot=spot, today=today, volume_map=vol_map, oi_map=oi_map, meta_map=self.recorded_meta) | {"line": self.line(o)}
            slim_cache[oid] = (sig, packed)
            return packed

        packed_options = []
        for o in list(self.orders):
            try:
                packed_options.append(pack_option(o))
            except Exception as exc:  # noqa: BLE001 - 坏一张只少一张
                self.note_bad_order(o, exc)
        if len(slim_cache) > len(self.orders) + 512:
            live_ids = {id(o) for o in self.orders}
            for stale_id in [k for k in slim_cache if k not in live_ids]:
                slim_cache.pop(stale_id, None)

        opt_tot_key = (self.made, len(self.orders))
        if self._option_total_cache is not None and self._option_total_cache[0] == opt_tot_key:
            option_total = self._option_total_cache[1]
        else:
            option_total = total(self.orders, contracts=True)
            self._option_total_cache = (opt_tot_key, option_total)

        dark_key = (self.dark.changed, len(dark))
        if self._dark_slim_cache is not None and self._dark_slim_cache[0] == dark_key:
            packed_dark = self._dark_slim_cache[1]
        else:
            packed_dark = [slim_dark(r) for r in dark]
            self._dark_slim_cache = (dark_key, packed_dark)
        if self._dark_total_cache is not None and self._dark_total_cache[0] == dark_key:
            dark_total = self._dark_total_cache[1]
        else:
            dark_total = total(dark)
            self._dark_total_cache = (dark_key, dark_total)

        lag = sorted(self.lag)
        live_today = bool(self.option_live() and self.opt_day and self.orders)
        option_fallback = None if live_today else self.option_fallback_day
        dark_fallback = None if (self.active() and dark and not self.dark_fallback_day) else (
            None if (self.active() and self.dark_fallback_day and str(self.dark_fallback_day)[:10] != str(self.day or "")[:10] and dark) else self.dark_fallback_day
        )
        if live_today and self.option_fallback_day:
            option_fallback = None
        dark_ok = self.ok.get("暗池", 0)
        stale = bool(self.active() and self.ok and time.time() - dark_ok > 30 and not dark)
        return {"day": self.day, "option_day": self.opt_day, "now": now.strftime("%H:%M:%S"), "top": TOP, "live": self.active(), "index": self.index,
                "options": packed_options, "dark": packed_dark,
                "option_total": option_total, "dark_total": dark_total, "errors": sorted(self.err), "lag": round(lag[len(lag) // 2], 1) if lag else None,
                "option_live": self.option_live(), "option_sync": self.option_sync, "dark_sync": self.dark_sync, "option_ready": not bool(getattr(self, "_opt_load_day", None)), "gex_walls": self.gex_walls(), "dark_ready": self.dark_ready_text(), "stale": stale,
                "option_fallback_day": option_fallback, "dark_fallback_day": dark_fallback,
                "option_count": len(self.orders), "dark_count": len(dark),
                "option_rows": len(self.options.rows), "option_index_ok": bool(getattr(self, "_option_index_ok", True)),
                "feed_status": self.feed_status_text()}
