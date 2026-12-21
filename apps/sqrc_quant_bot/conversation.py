"""Bounded, local Chinese conversation routing for the read-only SQRC bot.

No LLM, network, broker, shell, or arbitrary tool is invoked here. The local
router selects only deterministic SQRC analysis operations.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import re
import time
from typing import Callable


ALIASES = {
    "特斯拉": "TSLA", "Tesla": "TSLA", "台积电": "TSM", "台積電": "TSM",
    "美光": "MU", "微软": "MSFT", "微軟": "MSFT", "苹果": "AAPL",
    "英伟达": "NVDA", "英偉達": "NVDA", "英伟达公司": "NVDA",
    "谷歌": "GOOGL", "亚马逊": "AMZN", "亞馬遜": "AMZN",
    "SPCX": "SPCX", "VST": "VST", "MU": "MU", "TSLA": "TSLA",
}
_SYMBOL = re.compile(r"(?<![A-Z0-9])[A-Z]{1,5}(?:[.-][A-Z0-9]{1,4})?(?![A-Z0-9])")
_NON_TICKERS = {"S1", "S2", "RSI", "MACD", "SMA", "ATR", "ADX", "RVOL", "OBV", "AI"}
_ALLOWED_TOOLS = frozenset({"analyze", "report", "wave", "turtle", "flow", "quote", "status", "market", "clear", "help", "clarify"})


@dataclass(frozen=True)
class Intent:
    tool: str
    ticker: str = ""
    detail: bool = False


@dataclass
class _Session:
    touched: float
    last_ticker: str = ""
    turns: list[tuple[str, str]] = field(default_factory=list)
    last_request: float | None = None


class ConversationStore:
    """In-memory sessions keyed by guild/channel/user with TTL and hard bounds."""

    def __init__(self, *, ttl_seconds: int = 1800, max_sessions: int = 2048, max_turns: int = 8,
                 clock: Callable[[], float] = time.monotonic):
        self.ttl_seconds = ttl_seconds
        self.max_sessions = max_sessions
        self.max_turns = max_turns
        self._clock = clock
        self._sessions: dict[tuple[int, int, int], _Session] = {}

    def _expire(self, now: float) -> None:
        for key in [key for key, value in self._sessions.items() if now - value.touched > self.ttl_seconds]:
            self._sessions.pop(key, None)

    def last_ticker(self, key: tuple[int, int, int]) -> str:
        now = self._clock()
        self._expire(now)
        session = self._sessions.get(key)
        if session:
            session.touched = now
            return session.last_ticker
        return ""

    def remember(self, key: tuple[int, int, int], user_text: str, response: str, ticker: str = "") -> None:
        now = self._clock()
        self._expire(now)
        session = self._sessions.setdefault(key, _Session(now))
        session.touched = now
        if ticker:
            session.last_ticker = ticker
        # Keep structured route/ticker context only; never retain raw chat content.
        session.turns.append(("read_only_route", ticker or session.last_ticker))
        del session.turns[:-self.max_turns]
        if len(self._sessions) > self.max_sessions:
            oldest = sorted(self._sessions, key=lambda k: self._sessions[k].touched)
            for stale in oldest[:len(self._sessions) - self.max_sessions]:
                self._sessions.pop(stale, None)

    def allow_request(self, key: tuple[int, int, int], *, minimum_interval: float = 2.0) -> bool:
        now = self._clock()
        self._expire(now)
        session = self._sessions.setdefault(key, _Session(now))
        if session.last_request is not None and now - session.last_request < minimum_interval:
            return False
        session.last_request = now
        session.touched = now
        if len(self._sessions) > self.max_sessions:
            oldest = min(self._sessions, key=lambda item: self._sessions[item].touched)
            self._sessions.pop(oldest, None)
        return True

    def clear(self, key: tuple[int, int, int]) -> None:
        self._sessions.pop(key, None)


def parse_intent(text: str, last_ticker: str = "") -> Intent:
    """Map Chinese text to a fixed read-only tool schema; never executes text."""
    raw = str(text or "").strip()
    upper = raw.upper()
    symbols = set()
    for alias, symbol in ALIASES.items():
        matched = (bool(re.search(rf"(?<![A-Za-z0-9]){re.escape(alias)}(?![A-Za-z0-9])", raw, re.I))
                   if alias.isascii() else alias in raw)
        if matched:
            symbols.add(symbol)
    for candidate in _SYMBOL.findall(raw):
        if candidate == candidate.upper() and candidate not in _NON_TICKERS:
            symbols.add(candidate.replace(".", "-"))
    if len(symbols) > 1:
        return Intent("clarify")
    ticker = next(iter(symbols), "")
    for alias, symbol in sorted(ALIASES.items(), key=lambda item: len(item[0]), reverse=True):
        matched = (bool(re.search(rf"(?<![A-Za-z0-9]){re.escape(alias)}(?![A-Za-z0-9])", raw, re.I))
                   if alias.isascii() else alias in raw)
        if matched:
            ticker = symbol
            break
    if not ticker:
        ticker = last_ticker

    if any(word in raw for word in ("清除记忆", "清空记忆", "重置对话", "忘记刚才", "清除上下文")):
        return Intent("clear")
    if any(word in raw for word in ("详细报告", "完整报告", "详细分析", "全面分析", "给我报告")) or "/REPORT" in upper:
        return Intent("report", ticker, True)
    if any(word in upper for word in ("WAVE",)) or any(word in raw for word in ("第几浪", "波浪", "浪形", "艾略特")):
        return Intent("wave", ticker)
    if any(word in raw for word in ("海龟", "止损", "突破")) or (bool(re.search(r"(?<![A-Z0-9])S[12](?![A-Z0-9])", upper)) or "TURTLE" in upper):
        return Intent("turtle", ticker)
    if any(word in raw for word in ("大单", "主力", "资金", "恐惧贪婪", "情绪")):
        return Intent("flow", ticker)
    if any(word in raw for word in ("状态", "数据源", "连接", "延迟")):
        return Intent("status")
    if any(word in raw for word in ("大盘", "市场")):
        return Intent("market", "SPY")
    if any(word in raw for word in ("报价", "现价", "收盘价", "价格", "多少钱")):
        return Intent("quote", ticker)
    if any(word in raw for word in ("分析", "看看", "怎么看", "怎么样", "如何")) and ticker:
        return Intent("analyze", ticker)
    # A remembered ticker is context, not an instruction. Do not turn greetings,
    # thanks, or unrelated text into surprise analyses.
    explicit_ticker = bool(ticker and (symbols or any(
        (re.search(rf"(?<![A-Za-z0-9]){re.escape(alias)}(?![A-Za-z0-9])", raw, re.I)
         if alias.isascii() else alias in raw)
        for alias in ALIASES
    )))
    analysis_followup = any(word in raw for word in (
        "分析", "看看", "怎么看", "怎么样", "如何", "再看", "继续看", "帮我看",
    ))
    if ticker and (explicit_ticker or analysis_followup):
        return Intent("analyze", ticker)
    return Intent("help")


def validate_intent(intent: Intent) -> Intent:
    """Reject any tool outside the explicit read-only allowlist."""
    if intent.tool not in _ALLOWED_TOOLS:
        raise ValueError("tool_not_allowed")
    if intent.ticker and not re.fullmatch(r"[A-Z][A-Z0-9-]{0,9}", intent.ticker):
        raise ValueError("invalid_ticker")
    return intent



def may_handle_message(*, user_id: int, channel_id: int, guild_id: int | None,
                       is_bot: bool, private_channel: bool, addressed_to_bot: bool,
                       users: set[int], channels: set[int]) -> bool:
    """Fail-closed gate used before any conversational parsing or tool dispatch."""
    return (not is_bot and guild_id is not None and private_channel and addressed_to_bot
            and user_id in users and channel_id in channels)

def current_full_report(root, ticker: str, as_of: str):
    """Reuse a committed full report only when its stated session matches the card."""
    from pathlib import Path
    import re

    ticker = str(ticker).upper()
    if not re.fullmatch(r"[A-Z][A-Z0-9-]{0,9}", ticker) or not as_of:
        return None
    path = Path(root) / "reports" / "full" / f"{ticker}.md"
    try:
        text = path.read_text(encoding="utf-8")
    except (OSError, UnicodeError):
        return None
    match = re.search(rf"^#\s+{re.escape(ticker)}\s+完整分析报告\s*·\s*(\d{{4}}-\d{{2}}-\d{{2}})", text, re.M)
    if not match or match.group(1) != str(as_of)[:10]:
        return None
    return text


def with_current_snapshot_context(report: str, card: dict) -> str:
    """Attach current metadata and warn that a reused report's sections may differ in date."""
    return (f"本次行情卡快照：{card.get('as_of') or '未知'} · 来源 {card.get('data_source') or '未知'} · "
            f"质量 {card.get('data_quality') or card.get('result_status') or '未知'}。{card.get('data_quality_detail') or ''}\n"
            "报告文件标题日期匹配当前行情卡，不代表文件内每个数据章节都来自同一时点；请查看各节标注。\n\n"
            + str(report))


def detailed_report(card: dict) -> str:
    """Render only fields supplied by SQRC; unavailable dimensions are explicit."""
    from .analysis import render_text

    if card.get("result_status") != "snapshot":
        return render_text(card)
    i = card.get("indicators", {})
    def show(value):
        return "数据不足" if value is None else f"{value:.2f}"

    lines = [
        f"# {card['ticker']} 只读详细分析报告",
        f"数据日期：{card.get('as_of') or '未知'}；来源：{card.get('data_source') or '未知'}；会话：仓库日线快照（非实时）",
        f"质量：{card.get('data_quality', '未知')}。{card.get('data_quality_detail', '')}",
        "## 技术面（优先）",
        f"收盘 {show(card.get('close'))}；SMA20/60/200 {show(i.get('SMA20'))}/{show(i.get('SMA60'))}/{show(i.get('SMA200'))}；",
        f"RSI14 {show(i.get('RSI14'))}；MACD {show(i.get('MACD'))}；ADX14 {show(i.get('ADX14'))}；ATR14 {show(i.get('ATR14'))}；RVOL20 {show(i.get('RVOL20'))}；OBV斜率20 {show(i.get('OBV_SLOPE20'))}。",
        f"支撑/阻力：{show(i.get('support'))}/{show(i.get('resistance'))}（现有 swing-levels 算法；不代表确定价位）。",
        f"艾略特：{card.get('elliott', {}).get('label') or '不可用'}；方向 {card.get('elliott', {}).get('direction') or '不足'}；暂定={card.get('elliott', {}).get('provisional', '未知')}。备选浪计数：现有模块未提供。",
        "海龟：" + "；".join(f"{name} {card.get('turtle', {}).get(name, {}).get('event') or '无新事件'} / 止损 {show(card.get('turtle', {}).get(name, {}).get('stop'))}" for name in ("S1", "S2")),
        "## 资金与情绪",
        f"资金：{card.get('flow', {}).get('status', '未知')}，截至 {card.get('flow', {}).get('as_of') or '未知'}；" + ("、".join(f"{k} {show(v)}" for k, v in card.get('flow', {}).get('values', {}).items()) or "无字段可用") + "。盘中逐笔大单/净方向：本报告未读取实时流，不能据此确认。",
        f"情绪：{card.get('sentiment', {}).get('score') if card.get('sentiment', {}).get('score') is not None else '数据不足'} ({card.get('sentiment', {}).get('label', '未知')})，截至 {card.get('sentiment', {}).get('as_of') or '未知'}。",
        "## 其他维度与结论",
        "期权、基本面及宏观：本只读分析卡没有足够的同一时点数据，未纳入结论。",
        f"均值回归：{card.get('signal_type', {}).get('mean_reversion', '观察')}；趋势跟随：{card.get('signal_type', {}).get('trend_following', '观察')}。未经此处独立样本外校准，不给概率、胜率或仓位。",
        "结论：研究观察，不是买卖指令；正式权重 0。",
        "## 快速摘要",
        render_text(card),
    ]
    return "\n".join(lines)


