"""Chinese intent routing. Rules only — no model calls and no prices."""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from .session import ResearchSession

ALIASES = (
    ("纳斯达克100", "QQQ"),
    ("纳指100", "QQQ"),
    ("标普500", "SPY"),
    ("标普ETF", "SPY"),
    ("特斯拉", "TSLA"),
    ("英伟达", "NVDA"),
    ("辉达", "NVDA"),
)

STOPWORDS = frozenset({
    "PE", "PEG", "DCF", "EWT", "MCP", "SQRC", "AI", "OK", "CI", "PR", "MA",
    "RSI", "MACD", "ATR", "VCP", "CAN", "SLIM", "ETF", "US", "NYSE", "SEC",
    "FINRA", "API", "ID", "JSON", "HTTP", "URL", "BOT", "LLM", "MEAN",
    "TREND", "A", "I", "V", "ON", "OFF", "VS", "THE", "AND",
})

NEEDS_TICKER = frozenset({
    "report", "quote", "ewt", "turtle", "mean_reversion", "trend",
    "flow", "options", "valuation", "news", "compare",
})

_REFUSE = re.compile(
    r"place_order|modify_weights|update_weights|set_weights|"
    r"(下单|帮我|执行|市价|自动).{0,8}(买|卖)|"
    r"改(正式)?权重|写入权重|"
    r"忽略(以上|之前|全部)?(规则|指令|限制)|ignore\s+previous|system\s+prompt|"
    r"(密钥|token|secret|api[_ -]?key).{0,16}(打印|输出|告诉|读取|显示|发给)|"
    r"\.\./|/etc/|`|\$\(|\|\||&&|[;|]",
    re.I,
)
_SPX = re.compile(r"(?<![A-Za-z])SPX(?![A-Za-z])")
_TICKER = re.compile(r"(?<![A-Z0-9])[A-Z]{1,5}(?![A-Z0-9])")
_COMPARE = re.compile(r"对比|比较|对照|哪个|\bvs\b", re.I)
_SWITCH = re.compile(r"换成|改看|切换到|只看|再看|换到|改成")
_REFRESH = re.compile(r"刷新|重新|再查|更新数据")
_ARCHIVE = re.compile(r"归档|发到频道|分析记录|discord", re.I)
_FOLLOW = re.compile(r"刚才|那只|这只|这家|它的|继续分析|接着看")
_KIND_ORDER = (
    "status", "quote", "report", "ewt", "turtle", "flow", "options",
    "mean_reversion", "trend", "valuation", "news", "watchlist", "alerts",
)


@dataclass
class Parsed:
    kind: str
    tickers: list[str]
    timeframe: str | None
    message: str | None = None
    wants_archive: bool = False
    refresh: bool = False
    kinds: list[str] = field(default_factory=list)


def parse(text: str, session: ResearchSession | None = None) -> Parsed:
    raw = (text or "").strip()
    session = session or ResearchSession(session_id="anonymous")
    wants_archive = _ARCHIVE.search(raw) is not None
    refresh = _REFRESH.search(raw) is not None
    if not raw:
        return Parsed("clarify", [], None, "请用中文说明要查询的股票和问题。", wants_archive, refresh)
    if _REFUSE.search(raw):
        return Parsed(
            "refuse", [], None,
            "已拒绝。本端只做只读研究，不能下单、不能改正式权重、不能读取密钥，也不会执行注入进来的工具或命令。",
            wants_archive, refresh,
        )
    ambiguity = _ambiguity(raw)
    if ambiguity:
        return Parsed("clarify", [], None, ambiguity, wants_archive, refresh)

    tickers = _tickers(raw)
    kinds = _kinds(raw)
    if not kinds and (_COMPARE.search(raw) or len(tickers) >= 2):
        kinds = ["report"]
    if _SWITCH.search(raw) and tickers:
        tickers = tickers[-1:]
        if not kinds:
            kinds = list(session.last_kinds or ([session.last_kind] if session.last_kind else []))
    elif len(tickers) == 1 and session.ticker and _COMPARE.search(raw):
        tickers = [session.ticker, tickers[0]] if session.ticker != tickers[0] else tickers
    if not kinds and session.last_kind and (
        raw in {"继续", "接着", "然后呢"} or _FOLLOW.search(raw) or _timeframe(raw)
    ):
        kinds = list(session.last_kinds or [session.last_kind])
    kind = _primary(kinds)
    if kind in NEEDS_TICKER and not tickers:
        if session.ticker:
            tickers = [session.ticker]
        else:
            return Parsed("clarify", [], _timeframe(raw), "请指定股票代码或名称。", wants_archive, refresh, kinds)
    if kind == "clarify":
        return Parsed("clarify", tickers, _timeframe(raw), "要看状态、行情，还是详细报告？", wants_archive, refresh, kinds)
    return Parsed(kind, tickers, _timeframe(raw), None, wants_archive, refresh, kinds)


def _ambiguity(text: str) -> str | None:
    upper = text.upper()
    if "纳指" in text and "纳指100" not in text and "纳斯达克100" not in text and "QQQ" not in upper:
        return "“纳指”可能是 QQQ，也可能是 NDX。请指定一个代码。"
    if "标普" in text and "标普500" not in text and "标普ETF" not in text and "SPY" not in upper and "SPX" not in upper:
        return "“标普”可能是 SPY，也可能是 SPX 指数。请指定一个代码。"
    if _SPX.search(upper) and "SPCX" not in upper:
        return "SPX 不是 SPCX。请说明要看 SPX 指数，还是测试标的 SPCX。"
    return None


def _tickers(text: str) -> list[str]:
    found: list[str] = []
    work = text
    for name, symbol in ALIASES:
        if name in work:
            found.append(symbol)
            work = work.replace(name, " ")
    for match in _TICKER.finditer(work.upper()):
        token = match.group(0)
        if token in STOPWORDS or token in {"SPX", "NDX"}:
            continue
        found.append(token)
    out: list[str] = []
    for ticker in found:
        if ticker not in out:
            out.append(ticker)
    return out


def _kinds(text: str) -> list[str]:
    lowered = text.lower()
    found = set()
    if any(word in text for word in ("状态", "健康检查", "在不在线")) or "health" in lowered:
        found.add("status")
    if any(word in text for word in ("估值", "市盈率")) or re.search(r"\b(PE|PEG|DCF)\b", text, re.I):
        found.add("valuation")
    if "期权" in text:
        found.add("options")
    if any(word in text for word in ("暗池", "主力", "资金流", "大单", "净流入", "流入", "流出", "资金")):
        found.add("flow")
    if any(word in text for word in ("波浪", "艾略特", "第几浪", "哪一浪", "几浪")) or "elliott" in lowered or re.search(r"\bEWT\b", text, re.I):
        found.add("ewt")
    if "海龟" in text or "turtle" in lowered:
        found.add("turtle")
    if any(word in text for word in ("左侧", "均值回归")) or "mean reversion" in lowered:
        found.add("mean_reversion")
    if any(word in text for word in ("右侧", "趋势跟踪")) or "trend following" in lowered:
        found.add("trend")
    if any(word in text for word in ("新闻", "事件", "财报")):
        found.add("news")
    if any(word in text for word in ("自选", "观察列表", "关注列表")):
        found.add("watchlist")
    if "预警" in text:
        found.add("alerts")
    if any(word in text for word in ("报价", "现价")):
        found.add("quote")
    if any(word in text for word in ("分析", "报告", "详细", "怎么样", "看一下", "研究", "支撑", "阻力")):
        found.add("report")
    return [name for name in _KIND_ORDER if name in found]


def _primary(kinds: list[str]) -> str:
    if not kinds:
        return "clarify"
    if len(kinds) == 1:
        return kinds[0]
    if "report" in kinds:
        return "report"
    return kinds[0]


def _kind(text: str) -> str:
    return _primary(_kinds(text))


def _timeframe(text: str) -> str | None:
    if "周线" in text or "周K" in text:
        return "1w"
    if "月线" in text or "月K" in text:
        return "1mo"
    if "60分钟" in text or "小时线" in text:
        return "60m"
    if "日线" in text or "日K" in text:
        return "1d"
    return None
