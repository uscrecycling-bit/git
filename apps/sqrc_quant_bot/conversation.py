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
    """Explain the available snapshot while separating observations from validated signals."""
    from .analysis import render_text

    if card.get("result_status") != "snapshot":
        return render_text(card)
    i = card.get("indicators", {})
    close = card.get("close")

    def show(value, digits=2):
        if value is None:
            return "数据不足"
        try:
            return f"{float(value):,.{digits}f}"
        except (TypeError, ValueError):
            return "数据不足"

    def sma_position(value):
        if close is None or value is None or not value:
            return "无法比较（历史不足）"
        distance = float(close) / float(value) - 1
        side = "上方" if distance >= 0 else "下方"
        return f"收盘在均线{side} {abs(distance):.2%}"

    rsi = i.get("RSI14")
    if rsi is None:
        rsi_note = "RSI历史不足，不能判断动能区间"
    elif rsi >= 70:
        rsi_note = "处于常见的偏热区；趋势强时可长时间维持，不能单独当作反转信号"
    elif rsi <= 30:
        rsi_note = "处于常见的偏弱区；不能单独当作见底信号"
    else:
        rsi_note = "处于常见的30–70中间区间"

    adx = i.get("ADX14")
    if adx is None:
        adx_note = "ADX历史不足"
    elif adx >= 25:
        adx_note = "按常见经验阈值，趋势强度较高；ADX本身不提供方向"
    elif adx >= 20:
        adx_note = "按常见经验阈值，趋势强度开始显现；ADX本身不提供方向"
    else:
        adx_note = "按常见经验阈值，趋势强度偏弱；ADX本身不提供方向"

    atr_pct = (float(i["ATR14"]) / float(close)) if i.get("ATR14") is not None and close else None
    rvol = i.get("RVOL20")
    if rvol is None:
        rvol_note = "对比均量所需历史不足"
    elif rvol > 1:
        rvol_note = f"高于此前20日均量约 {(float(rvol) - 1):.1%}"
    else:
        rvol_note = f"低于此前20日均量约 {(1 - float(rvol)):.1%}"

    wave = card.get("elliott", {})
    wave_label = wave.get("label") or "未能确认"
    raw_pivots = wave.get("pivots")
    if raw_pivots is None:
        pivots = []
    elif hasattr(raw_pivots, "to_dict"):
        try:
            pivots = raw_pivots.to_dict(orient="records")
        except (TypeError, ValueError):
            pivots = []
    elif isinstance(raw_pivots, (list, tuple)):
        pivots = list(raw_pivots)
    else:
        pivots = []
    pivot_text = "；".join(
        f"{item.get('kind', '?')} {item.get('price', '?')}（确认日 {item.get('confirm', '?')}）"
        for item in pivots[-6:] if isinstance(item, dict)
    ) or "模块未提供可列出的已确认拐点"
    turtle_lines = []
    for name in ("S1", "S2"):
        state = card.get("turtle", {}).get(name, {})
        if not isinstance(state, dict):
            state = {}
        turtle_lines.append(
            f"- **{name}**：事件 {state.get('event') or '无新事件'}；"
            f"N {show(state.get('N'))}；入场通道 {show(state.get('entry_high'))}；"
            f"离场通道 {show(state.get('exit_low'))}；模型止损 {show(state.get('stop'))}；"
            f"模型单位数 {show(state.get('units'), 0)}。这些是模型状态，不是实际持仓或下单建议。"
        )

    flow = card.get("flow", {})
    flow_values = flow.get("values", {}) if isinstance(flow.get("values", {}), dict) else {}
    flow_fields = "；".join(f"{key} {show(value)}（数据源原始单位）"
                            for key, value in flow_values.items()) or "没有可用字段"
    sentiment = card.get("sentiment", {})
    methods = card.get("methods", {})
    method_lines = "\n".join(f"- **{name}**：{value}" for name, value in methods.items()) or "- 数据不足"

    lines = [
        f"# {card['ticker']} 只读量化分析报告",
        f"报告数据日：{card.get('as_of') or '未知'}；来源：{card.get('data_source') or '未知'}；"
        "数据类型：仓库日线快照，非实时行情。",
        f"数据质量：{card.get('data_quality', '未知')}。{card.get('data_quality_detail', '')}",
        "",
        "## ① 技术面（优先）",
        f"- **均线位置**：收盘 {show(close)}；SMA20 {show(i.get('SMA20'))}（{sma_position(i.get('SMA20'))}）；"
        f"SMA60 {show(i.get('SMA60'))}（{sma_position(i.get('SMA60'))}）；"
        f"SMA200 {show(i.get('SMA200'))}（{sma_position(i.get('SMA200'))}）。这里只描述当前相对位置；"
        "该卡未计算均线的历史斜率或交叉日期。",
        f"- **RSI(14)**：{show(rsi)}。{rsi_note}；阈值为常见读法，不是本模型验证过的交易规则。",
        f"- **MACD**：MACD {show(i.get('MACD'))}，信号线 {show(i.get('MACD_signal'))}。"
        "当前卡未提供前值对比，因此不声称发生金叉、死叉或柱体扩大。",
        f"- **ADX(14)**：{show(adx)}。{adx_note}。",
        f"- **波动**：ATR(14) {show(i.get('ATR14'))}，约为收盘价的 {show(atr_pct * 100) if atr_pct is not None else '数据不足'}%；"
        "ATR衡量近期绝对波幅，不判断涨跌方向。",
        f"- **相对成交量**：RVOL20 {show(rvol)}。{rvol_note}；基准使用此前20日均量，"
        "高成交量本身不区分买卖方向。",
        f"- **OBV**：20日斜率 {show(i.get('OBV_SLOPE20'))}；这是价格方向与成交量累计的观察项，"
        "不是机构资金身份识别。",
        f"- **支撑/阻力**：{show(i.get('support'))} / {show(i.get('resistance'))}。"
        "由现有 swing-levels 方法从近期摆动高低点识别（回看上限120日）；它们是候选价区，不是确定价位。",
        "",
        "## 波浪与海龟模型（观察）",
        f"- **艾略特波浪**：标签 {wave_label}；方向 {wave.get('direction') or '不足'}；"
        f"暂定={wave.get('provisional', '未知')}；模块 {wave.get('model', '未知')}。"
        f"最近可列出的确认拐点：{pivot_text}。模块未输出备选计数或失效价位时，不补造替代浪形。",
        *turtle_lines,
        "",
        "## 其他技术方法观察（未经单独验证）",
        method_lines,
        "",
        "## ② 主力资金与 ③ 市场情绪",
        f"- **资金**：状态 {flow.get('status', '未知')}；截至 {flow.get('as_of') or '未知'}；"
        f"字段：{flow_fields}。当前卡仅读取数据源提供的最新行，没有足够的1/5/20日累计窗口；"
        "字段不能证明具体机构身份或盘中实时净买卖；由于本卡没有接入实时逐笔流，不能据此确认盘中大单方向。",
        f"- **恐惧贪婪**：{show(sentiment.get('score'))}（{sentiment.get('label', '未知')}）；"
        f"截至 {sentiment.get('as_of') or '未知'}。来源状态 {sentiment.get('status', '未知')}。"
        "评分刻度及阈值沿用源数据，不把它转换成上涨概率。",
        "",
        "## ④ 期权、⑤ 基本面、⑥ 宏观",
        "本分析卡没有为该标的提供同一时点、可核对来源的数据，因此这三项标记为数据不足，"
        "不参与结论，也不推测期权墙、估值或宏观方向。",
        "",
        "## 结论与验证状态",
        "- 均值回归和趋势跟随均为观察项；这里没有独立样本外校准，不报告胜率、概率或仓位。",
        "- 当前报告是单一数据日快照，未计算SMA/价格的多期变化路径或相对SPY强弱，"
        "也没有用缺失数据补值。",
        "- 信号状态：观察；正式权重 0。内容是研究说明，不是买卖指令。",
        "",
        "## 原始行情卡摘要",
        render_text(card),
    ]
    return "\n".join(lines)



