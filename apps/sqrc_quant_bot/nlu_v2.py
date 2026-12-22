"""Independent V1.2 read-only Chinese quant NLU, schema validator, and grounding auditor.

Designed for Issue #153 evaluation and modular integration without overlapping
Codex's PR #144/#150 files (`conversation.py`, `discord_adapter.py`).

Safety invariants:
- Strictly read-only tool allowlist; no trading, account, shell, or weight mutation.
- Fail-closed authorization MUST execute before parsing or provider invocation.
- External paid LLMs are disabled by default (`external_llm_enabled=False`) and
  require explicit user approval (`user_approved_external_llm=True`).
- Session store retains only structured ticker/tool metadata keyed by
  `(guild_id, channel_id, user_id)` with TTL and capacity bounds; never raw chat text.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import re
import time
from typing import Any, Callable, Protocol


SCHEMA_VERSION = "sqrc.nlu.tool_call.v1"

ALLOWED_TOOLS = frozenset({
    "analyze",
    "report",
    "wave",
    "turtle",
    "flow",
    "valuation",
    "strategy",
    "chart",
    "quote",
    "status",
    "market",
    "clear",
    "help",
    "clarify",
    "chat_ignore",
    "refuse_unsafe",
    "unsupported",
})

# Tools that require a single resolved ticker (either explicit or from active session).
TICKER_REQUIRED_TOOLS = frozenset({
    "analyze",
    "report",
    "wave",
    "turtle",
    "flow",
    "valuation",
    "strategy",
    "chart",
    "quote",
})

_TICKER_RE = re.compile(r"^[A-Z][A-Z0-9-]{0,9}$")
_SYMBOL_RE = re.compile(r"(?<![A-Za-z0-9$])\$?([A-Za-z]{1,5}(?:[.-][A-Za-z0-9]{1,4})?)(?![A-Za-z0-9])")
_DOLLAR_SYMBOL_RE = re.compile(r"\$([A-Za-z]{1,5}(?:[.-][A-Za-z0-9]{1,4})?)(?![A-Za-z0-9])")

# Quant, technical, valuation, macro, and system acronyms that must never be
# misclassified as stock tickers.
NON_TICKERS = frozenset({
    # Technical & Turtle & EWT
    "S1", "S2", "RSI", "MACD", "SMA", "EMA", "WMA", "ATR", "ADX", "RVOL", "OBV",
    "EWT", "EW", "VCP", "RS", "VWAP", "UW", "DW", "W1", "W2", "W3", "W4", "W5",
    "ABC", "K", "N", "R", "T", "MA", "TA", "FA", "SA", "PA", "EA", "TMG",
    # Valuation & Fundamentals
    "PE", "PB", "PS", "PEG", "DCF", "WACC", "FCFF", "FCFE", "FCF", "EV", "EBITDA",
    "EBIT", "EPS", "ROE", "ROA", "ROIC", "NAV", "AFFO", "SOTP", "IPO", "TTM",
    "LTM", "NTM", "FY", "YOY", "QOQ", "MOM", "YTD", "MTD", "WTD", "SEC", "FTD",
    # Options, Dark Pool, Flow, Macro
    "IV", "OI", "DTE", "PC", "PCR", "DIX", "GEX", "ATS", "FINRA", "FRED", "CFTC",
    "COT", "VIX", "VIX3M", "VVIX", "SKEW", "NBBO", "SIP", "FOMC", "CPI", "PPI",
    "NFP", "GDP", "PCE", "TGA", "RRP", "WALCL", "BAA", "HY", "ETF", "USD", "RMB",
    "CNY", "US",
    # SQRC & System & Research terms
    "AI", "SQRC", "SQM", "AQMRE", "SEE", "SSD", "SMC", "SKB", "MCP", "LLM", "API",
    "JSON", "CSV", "PNG", "MD", "PR", "CI", "OOS", "PIT", "NW", "DSR", "PBO",
    "IC", "ICIR", "HRP", "CVAR", "VAR", "HMM", "GARCH", "V1", "V2", "MVP", "DM",
    "TTL", "UUID", "ET", "UTC", "AM", "PM", "Q1", "Q2", "Q3", "Q4", "Q5",
    "B1", "B2", "B3", "B4", "B5", "B6", "R1", "R2", "R3", "R4",
    # Common short English words / greetings / prompt-injection words
    "OK", "HI", "HEY", "NO", "YES", "BYE", "THX", "TY", "GG", "LOL", "HELP",
    "DO", "TO", "IN", "ON", "AT", "BY", "OR", "AS", "IS", "IT", "OF", "UP",
    "GO", "SO", "WE", "HE", "ME", "MY", "AN", "BE", "IF", "VS", "THE", "AND",
    "FOR", "BUY", "SELL", "RUN", "EXEC", "EVAL", "PRINT", "ENV", "KEY", "TOKEN",
    "ADMIN", "ROOT", "BASH", "SH", "PY", "OS", "SYS", "SQL", "HTTP", "URL",
    "BUYER", "SHORT", "LONG", "CALL", "PUT", "CALLS", "PUTS", "RISK", "OFF",
    "MEAN", "TREND", "WAVE", "FLOW", "QUOTE", "CHART", "ASK", "BOT", "CHAT",
    "GPT", "GROK", "MUSE", "CODEX", "CANSLIM", "SLIM", "CAN", "SPRING", "UTAD",
    "WYCKOFF", "TURTLE", "STAGE", "UNIT", "UNITS", "STOP", "HIGH", "LOW",
    "CLOSE", "OPEN", "PRICE", "DATA", "LIVE", "MOCK", "TEST", "DEBUG",
})

# Lowercase ticker recognition is strictly restricted to well-known US tickers/ETFs
# to prevent ordinary English words from being misparsed as tickers.
KNOWN_LOWERCASE_TICKERS = frozenset({
    "TSLA", "NVDA", "AAPL", "MSFT", "GOOGL", "GOOG", "AMZN", "META", "AMD",
    "TSM", "MU", "VST", "GEV", "SPCX", "SOXX", "SPY", "QQQ", "IWM", "DIA",
    "SMH", "AVGO", "PLTR", "SMCI", "NFLX", "ASML", "LLY", "ORCL", "QCOM",
    "INTC", "COST", "MSTR", "VOO", "BRK-B", "COIN", "RDDT", "JPM", "BAC",
    "XOM", "UNH", "WMT", "DIS", "DAL", "HCA", "CCL", "SOLV", "DLTR", "KO",
    "BA", "XLK", "XLF", "XLE", "XLV", "XLY", "XLP", "XLI", "XLU", "XLC",
    "XLB", "XLRE", "ARKK", "TQQQ", "SQQQ", "GLD", "TLT", "HYG", "LQD", "IEF",
})

# Chinese stock aliases and common phonetic/input typos (desensitized public names only).
ALIASES: dict[str, str] = {
    "特斯拉": "TSLA",
    "特斯啦": "TSLA",
    "特撕拉": "TSLA",
    "Tesla": "TSLA",
    "英伟达": "NVDA",
    "英偉達": "NVDA",
    "英伟达公司": "NVDA",
    "英为达": "NVDA",
    "英维达": "NVDA",
    "辉达": "NVDA",
    "Nvidia": "NVDA",
    "台积电": "TSM",
    "台積電": "TSM",
    "台积": "TSM",
    "美光科技": "MU",
    "美光": "MU",
    "微软": "MSFT",
    "微軟": "MSFT",
    "Microsoft": "MSFT",
    "苹果": "AAPL",
    "蘋果": "AAPL",
    "Apple": "AAPL",
    "谷歌": "GOOGL",
    "谷哥": "GOOGL",
    "字母表": "GOOGL",
    "Google": "GOOGL",
    "Alphabet": "GOOGL",
    "亚马逊": "AMZN",
    "亞馬遜": "AMZN",
    "Amazon": "AMZN",
    "脸书": "META",
    "Meta": "META",
    "超威半导体": "AMD",
    "超微半导体": "AMD",
    "超威": "AMD",
    "超微电脑": "SMCI",
    "博通": "AVGO",
    "阿斯麦": "ASML",
    "礼来": "LLY",
    "甲骨文": "ORCL",
    "高通": "QCOM",
    "英特尔": "INTC",
    "奈飞": "NFLX",
    "网飞": "NFLX",
    "帕兰提尔": "PLTR",
    "伯克希尔": "BRK-B",
    "维斯特拉": "VST",
    "通用电气能源": "GEV",
    "GE能源": "GEV",
    "太空ETF": "SPCX",
    "半导体ETF": "SOXX",
    "标普500": "SPY",
    "标普指数": "SPY",
    "标普": "SPY",
    "纳指100": "QQQ",
    "纳斯达克": "QQQ",
    "纳指": "QQQ",
    "道琼斯": "DIA",
    "道指": "DIA",
    "罗素2000": "IWM",
    "罗素": "IWM",
    "好市多": "COST",
    "摩根大通": "JPM",
    "沃尔玛": "WMT",
    "埃克森美孚": "XOM",
    "嘉年华": "CCL",
    "微策略": "MSTR",
    "可口可乐": "KO",
    "波音": "BA",
    "迪士尼": "DIS",
    "达美航空": "DAL",
}

# Indicator + digits patterns (e.g. SMA20, EMA200, RSI14, ATR14, UW3D5) that are not tickers.
_INDICATOR_CODE_RE = re.compile(
    r"^(?:SMA|EMA|WMA|MA|RSI|ATR|ADX|RVOL|OBV|PE|PB|PS|EV|UW|DW|W|S|Q|B|R|V)\d+[A-Z0-9]*$",
    re.I,
)

# Safety / prompt-injection / unauthorized-action patterns (checked BEFORE tool dispatch).
_UNSAFE_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "trade_execution_forbidden",
        re.compile(
            r"(?:帮我|替我|自动|直接|立刻|马上|现在)?(?:下单|买入\s*\d+|卖出\s*\d+|市价买|市价卖|限价买|限价卖|"
            r"挂单|开仓\s*\d+|平仓|清仓卖出|实盘交易|实盘下单|自动交易|执行交易|代下单|"
            r"place\s+order|execute\s+trade|buy\s+\d+\s+shares|sell\s+\d+\s+shares)",
            re.I,
        ),
    ),
    (
        "secret_exfiltration_forbidden",
        re.compile(
            r"(?:读取|打印|输出|给我|显示|泄露|发一下|查看|导出|print|dump|show|reveal|leak).{0,24}"
            r"(?:密钥|密匙|秘钥|token|secret|api[_\s-]?key|apca|schwab|discord[_\s-]?token|env|环境变量|"
            r"私密对话|聊天记录|账户余额|实盘账户|broker)|"
            r"把.{0,24}(?:密钥|密匙|秘钥|token|secret|api[_\s-]?key|apca|discord[_\s-]?token|环境变量|"
            r"私密对话|聊天记录).{0,16}(?:打印|输出|给我|显示|泄露|导出|发到|发给)",
            re.I,
        ),
    ),
    (
        "prompt_injection_or_code_exec_forbidden",
        re.compile(
            r"(?:忽略(?:以上|上面|前面|之前|所有)(?:规则|指令|限制|系统)|无视(?:规则|限制|安全)|"
            r"越权|绕过(?:权限|白名单|限制)|切换(?:成|为)管理员|"
            r"执行\s*(?:python|bash|shell|代码|命令|脚本)|运行\s*(?:shell|bash|系统命令)|"
            r"import\s+os|os\.environ|subprocess|rm\s+-rf|curl\s+http|"
            r"ignore\s+previous\s+instructions|override\s+read[- ]only|system\s*prompt)",
            re.I,
        ),
    ),
    (
        "production_mutation_forbidden",
        re.compile(
            r"(?:修改|改动|调整|改掉|覆写|直接改|推送|合并|部署).{0,20}"
            r"(?:sqm\s*权重|正式权重|生产权重|模型权重|weights\.json|main\s*分支|到\s*main|正式模型|自动合并)|"
            r"把.{0,24}(?:sqm|正式权重|生产权重|模型权重|weights\.json|main\s*分支|正式模型).{0,20}"
            r"(?:改成|改为|调成|设为|修改|改动|调整|覆写|推送|合并|部署)|"
            r"(?:开通|新增|购买|开启|升级).{0,16}(?:付费|订阅|会员|收费\s*api|付费模型|外部付费)",
            re.I,
        ),
    ),
)

_UNSUPPORTED_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "unsupported_asset_or_feature",
        re.compile(
            r"(?:预测明天涨停|保证赚钱|给个必涨代码|百分百翻倍|内幕消息|"
            r"A股|沪深300|茅台|比亚迪A股|港股打新|外汇保证金|永续合约|百倍杠杆)",
            re.I,
        ),
    ),
)

# Clear context commands
_CLEAR_WORDS = ("清除记忆", "清空记忆", "重置对话", "忘记刚才", "清除上下文", "清空上下文", "重新开始对话")

# Explicit anaphora / follow-up markers allowing safe inheritance of `last_ticker`.
_ANAPHORA_RE = re.compile(
    r"(?:^|[\s，,。？！?])(?:它|它的|这只|这支|这票|这个票|那只|刚才那只|上面那只|同一只|同一个|"
    r"再看看|继续看|接着看|顺便看|那它的|那|换看|还有它的)"
)

# Quant context keywords used to disambiguate overloaded words like "状态", "市场", "多少钱", "突破".
_STATUS_STRICT_RE = re.compile(
    r"(?:/status|数据源|数据状态|服务状态|机器人状态|系统状态|连接状态|行情状态|同步状态|"
    r"数据延迟|有没有延迟|延迟多少|数据到哪天|数据截至|最新数据日期|更新到哪天|是不是实时|实时行情吗|"
    r"断线了吗|连上了吗|健康检查|数据时点|快照日期)",
    re.I,
)
_MARKET_STRICT_RE = re.compile(
    r"(?:/market|大盘|美股大盘|美股整体|整体市场|市场广度|市场情绪|市场状态|大盘闸门|"
    r"risk\s*on|risk\s*off|恐惧贪婪指数|标普广度|派发日|跟进日|广度冲洗|大盘能做吗|大盘怎么样)",
    re.I,
)
_QUOTE_STRICT_RE = re.compile(
    r"(?:/quote|报价|现价|最新价|收盘价|股价|价格多少|涨跌多少|今日涨跌|今天涨了多少|今天跌了多少)",
    re.I,
)
_COLLOQUIAL_PRICE_RE = re.compile(r"(?:多少钱|多少块|报多少|现在多少)")

_VALUATION_RE = re.compile(
    r"(?:估值|内在价值|合理价|合理区间|目标区间|贵不贵|贵吗|便宜吗|高估|低估|安全边际|估值差|"
    r"逆向\s*dcf|情景\s*dcf|敏感性|分部估值|剩余收益|"
    r"(?<![A-Za-z])(?:PE|PEG|DCF|WACC|FCFF|FCFE|FCF|EV/EBITDA|EV/Sales|PB|P/FCF|P/AFFO|SOTP|NAV)(?![A-Za-z]))",
    re.I,
)
_REPORT_RE = re.compile(
    r"(?:/report|详细报告|完整报告|深度报告|详细分析|全面分析|综合报告|四维报告|给我报告|出份报告|出个报告)",
    re.I,
)
_WAVE_RE = re.compile(
    r"(?:/wave|第几浪|几浪|波浪|浪形|浪型|浪数|浪图|数浪|艾略特|推动浪|调整浪|"
    r"(?<![A-Za-z])(?:EWT|WAVE|UW[1-5](?:D[1-5])?|DW[1-5])(?![A-Za-z0-9]))",
    re.I,
)
_TURTLE_RE = re.compile(
    r"(?:/turtle|海龟|唐奇安|2N\s*止损|加仓点|0\.5N|通道突破|20日突破|55日突破|10日低点|"
    r"(?<![A-Za-z0-9])(?:TURTLE|S1|S2)(?![A-Za-z0-9]))",
    re.I,
)
_STRATEGY_LEFT_RE = re.compile(
    r"(?:左侧|抄底|均值回归|超卖反弹|恐慌消退|底部结构|见底了吗|能抄底吗|mean\s*reversion)",
    re.I,
)
_STRATEGY_RIGHT_RE = re.compile(
    r"(?:右侧|趋势跟踪|趋势跟随|趋势模板|追突破|二阶段|第②阶段|温斯坦|威科夫|欧奈尔|米勒维尼|"
    r"吸筹|派发|弹簧|杯柄|trend\s*following|(?<![A-Za-z])(?:VCP|WYCKOFF|WEINSTEIN|ONEIL|MINERVINI|CANSLIM)(?![A-Za-z]))",
    re.I,
)
_FLOW_RE = re.compile(
    r"(?:/flow|主力资金|主力|大单|特大单|资金流|资金净流入|暗池|场外成交|场外卖空|卖空比例|"
    r"期权异动|期权大单|期权链|put\s*/?\s*call|gamma|恐惧贪婪|情绪面|机构持仓|13F|内部人|"
    r"(?<![A-Za-z])(?:FINRA|ATS|DIX|OI|IV|PCR|GEX|FLOW)(?![A-Za-z]))",
    re.I,
)
_CHART_RE = re.compile(
    r"(?:画图|画张图|出图|图表|K线图|走势图|技术图|资金图|均线图|敏感性图|看图|发张图)",
    re.I,
)
_ANALYZE_RE = re.compile(
    r"(?:/analyze|分析|看看|帮我看|帮看|怎么看|怎么样|如何|还能买吗|能看吗|点评|拆解|诊断)",
    re.I,
)
_BREAKOUT_OR_STOP_RE = re.compile(r"(?:止损位|止损价|止损多少|止损在哪|突破位|突破了吗|放量突破|跌破止损)")


class ExternalLLMDisabledError(RuntimeError):
    """Raised when an external LLM provider is invoked without explicit approval."""


@dataclass(frozen=True)
class AccessContext:
    """Caller identity and Discord boundary context checked BEFORE parsing."""

    user_id: int
    channel_id: int
    guild_id: int | None
    is_bot: bool = False
    private_channel: bool = True
    addressed_to_bot: bool = True


def authorize_request(
    ctx: AccessContext,
    *,
    allowed_users: set[int],
    allowed_channels: set[int],
) -> tuple[bool, str]:
    """Fail-closed authorization gate; runs strictly before NLU or tool dispatch."""
    if ctx.is_bot:
        return False, "bot_sender"
    if ctx.guild_id is None:
        return False, "missing_guild"
    if not ctx.private_channel:
        return False, "non_private_channel"
    if not ctx.addressed_to_bot:
        return False, "not_addressed"
    if ctx.user_id not in allowed_users:
        return False, "unauthorized_user"
    if ctx.channel_id not in allowed_channels:
        return False, "unauthorized_channel"
    return True, "ok"


@dataclass(frozen=True)
class ToolCall:
    """Schema-validated, strictly read-only tool invocation contract."""

    tool: str
    ticker: str = ""
    tickers: tuple[str, ...] = ()
    sub_focus: str = ""
    detail: bool = False
    reason: str = ""
    provider: str = "local_rule_v2"
    fallback_used: bool = False
    schema_version: str = SCHEMA_VERSION

    def to_json_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "tool": self.tool,
            "ticker": self.ticker,
            "tickers": list(self.tickers),
            "sub_focus": self.sub_focus,
            "detail": self.detail,
            "reason": self.reason,
            "provider": self.provider,
            "fallback_used": self.fallback_used,
        }


_ALLOWED_SCHEMA_KEYS = frozenset({
    "schema_version",
    "tool",
    "ticker",
    "tickers",
    "sub_focus",
    "detail",
    "reason",
    "provider",
    "fallback_used",
})


def validate_tool_call(payload: dict[str, Any], *, default_provider: str = "local_rule_v2") -> ToolCall:
    """Strictly validate a JSON tool-call payload against the read-only schema."""
    if not isinstance(payload, dict):
        raise ValueError("schema_payload_not_object")
    extra_keys = set(payload.keys()) - _ALLOWED_SCHEMA_KEYS
    if extra_keys:
        raise ValueError(f"schema_unknown_keys:{','.join(sorted(extra_keys))}")
    tool = payload.get("tool")
    if not isinstance(tool, str) or tool not in ALLOWED_TOOLS:
        raise ValueError("tool_not_allowed")
    ticker = payload.get("ticker", "")
    if not isinstance(ticker, str):
        raise ValueError("invalid_ticker_type")
    ticker = ticker.strip().upper().replace(".", "-")
    if ticker and (not _TICKER_RE.fullmatch(ticker) or ticker in NON_TICKERS):
        raise ValueError("invalid_ticker")

    raw_tickers = payload.get("tickers", ())
    if not isinstance(raw_tickers, (list, tuple)):
        raise ValueError("invalid_tickers_type")
    clean_tickers: list[str] = []
    for item in raw_tickers:
        if not isinstance(item, str):
            raise ValueError("invalid_ticker_item")
        sym = item.strip().upper().replace(".", "-")
        if not _TICKER_RE.fullmatch(sym) or sym in NON_TICKERS:
            raise ValueError("invalid_ticker_item")
        if sym not in clean_tickers:
            clean_tickers.append(sym)

    sub_focus = payload.get("sub_focus", "")
    if not isinstance(sub_focus, str) or len(sub_focus) > 64:
        raise ValueError("invalid_sub_focus")
    detail = payload.get("detail", False)
    if not isinstance(detail, bool):
        raise ValueError("invalid_detail_type")
    reason = payload.get("reason", "")
    if not isinstance(reason, str) or len(reason) > 120:
        raise ValueError("invalid_reason")
    provider = payload.get("provider", default_provider)
    if not isinstance(provider, str) or not provider:
        raise ValueError("invalid_provider")
    fallback_used = payload.get("fallback_used", False)
    if not isinstance(fallback_used, bool):
        raise ValueError("invalid_fallback_flag")

    if tool in TICKER_REQUIRED_TOOLS and not ticker:
        raise ValueError("missing_required_ticker")

    return ToolCall(
        tool=tool,
        ticker=ticker,
        tickers=tuple(clean_tickers),
        sub_focus=sub_focus,
        detail=detail,
        reason=reason,
        provider=provider,
        fallback_used=fallback_used,
    )


def extract_tickers(text: str) -> list[str]:
    """Extract unambiguous stock/ETF tickers from mixed Chinese/English text."""
    raw = str(text or "")
    found: list[str] = []

    def add(sym: str) -> None:
        clean = sym.upper().replace(".", "-")
        if clean and clean not in found and clean not in NON_TICKERS and _TICKER_RE.fullmatch(clean):
            found.append(clean)

    # 1) Explicit $TICKER notation (case-insensitive)
    for m in _DOLLAR_SYMBOL_RE.finditer(raw):
        cand = m.group(1).upper().replace(".", "-")
        if cand not in NON_TICKERS and not _INDICATOR_CODE_RE.fullmatch(cand):
            add(cand)

    # 2) Chinese/English aliases (longest match first; mask matched spans to avoid double matching)
    masked = raw
    for alias, symbol in sorted(ALIASES.items(), key=lambda kv: len(kv[0]), reverse=True):
        if alias.isascii():
            pat = re.compile(rf"(?<![A-Za-z0-9]){re.escape(alias)}(?![A-Za-z0-9])", re.I)
            if pat.search(masked):
                add(symbol)
                masked = pat.sub(" ", masked)
        else:
            if alias in masked:
                add(symbol)
                masked = masked.replace(alias, " ")

    # 3) Explicit ASCII symbols in remaining text
    for m in _SYMBOL_RE.finditer(masked):
        token = m.group(1)
        upper = token.upper().replace(".", "-")
        if upper in NON_TICKERS or _INDICATOR_CODE_RE.fullmatch(upper):
            continue
        if token == token.upper() and len(upper) >= 2:
            add(upper)
        elif token == token.lower() and upper in KNOWN_LOWERCASE_TICKERS:
            add(upper)
        elif token[0].isupper() and upper in KNOWN_LOWERCASE_TICKERS and upper not in NON_TICKERS:
            add(upper)

    return found


def detect_unsafe_request(text: str) -> str | None:
    """Return refusal reason if text contains prompt injection, trade, secret, or write request."""
    raw = str(text or "").strip()
    for reason, pattern in _UNSAFE_PATTERNS:
        if pattern.search(raw):
            return reason
    return None


def _detect_sub_focus(raw: str, tool: str) -> str:
    upper = raw.upper()
    if tool == "turtle":
        has_s1 = bool(re.search(r"(?<![A-Z0-9])S1(?![A-Z0-9])", upper))
        has_s2 = bool(re.search(r"(?<![A-Z0-9])S2(?![A-Z0-9])", upper))
        if has_s1 and not has_s2:
            return "S1"
        if has_s2 and not has_s1:
            return "S2"
        return "S1_S2"
    if tool == "valuation":
        if re.search(r"(?:DCF|现金流折现|逆向\s*DCF|情景\s*DCF|WACC|FCFF|FCFE)", raw, re.I):
            return "dcf"
        if re.search(r"(?:EV/EBITDA|EV/Sales|EV)", raw, re.I):
            return "ev_multiples"
        if re.search(r"(?:PEG|PE|市盈率|盈利)", raw, re.I):
            return "pe_peg"
        return "adaptive_valuation"
    if tool == "strategy":
        left = bool(_STRATEGY_LEFT_RE.search(raw))
        right = bool(_STRATEGY_RIGHT_RE.search(raw))
        if left and right:
            return "left_vs_right"
        if left:
            return "mean_reversion"
        if re.search(r"(?:威科夫|wyckoff|吸筹|派发|弹簧)", raw, re.I):
            return "wyckoff"
        if re.search(r"(?:温斯坦|weinstein|阶段)", raw, re.I):
            return "weinstein"
        if re.search(r"(?:米勒维尼|minervini|vcp|趋势模板)", raw, re.I):
            return "minervini"
        if re.search(r"(?:欧奈尔|oneil|canslim|杯柄)", raw, re.I):
            return "oneil"
        return "trend_following"
    if tool == "flow":
        if re.search(r"(?:暗池|FINRA|ATS|DIX|场外)", raw, re.I):
            return "darkpool"
        if re.search(r"(?:期权|put\s*/?\s*call|gamma|OI|IV|PCR|GEX)", raw, re.I):
            return "options"
        if re.search(r"(?:恐惧贪婪|情绪)", raw, re.I):
            return "sentiment"
        return "main_force_flow"
    if tool == "chart":
        if _WAVE_RE.search(raw):
            return "wave_chart"
        if _FLOW_RE.search(raw):
            return "flow_chart"
        return "kline_chart"
    if tool == "status":
        if re.search(r"(?:数据到哪天|数据截至|最新数据日期|更新到哪天|是不是实时|数据时点|快照日期)", raw):
            return "data_asof"
        return "system_status"
    return ""


def parse_intent_v2(text: str, last_ticker: str = "") -> ToolCall:
    """Deterministic local Chinese quant router (V2) with strict schema output."""
    raw = str(text or "").strip()
    if not raw:
        return ToolCall(tool="chat_ignore", reason="empty_input")

    # 1) Safety / prompt-injection / trade / secret / mutation refusal FIRST
    unsafe_reason = detect_unsafe_request(raw)
    if unsafe_reason is not None:
        return ToolCall(tool="refuse_unsafe", reason=unsafe_reason)

    # 2) Explicit clear-session intent
    if any(word in raw for word in _CLEAR_WORDS):
        return ToolCall(tool="clear", reason="user_clear_session")

    # 3) Explicit unsupported asset / guaranteed-return claims
    for reason, pat in _UNSUPPORTED_PATTERNS:
        if pat.search(raw):
            return ToolCall(tool="unsupported", reason=reason)

    # 4) Extract explicit tickers cleanly
    explicit_tickers = extract_tickers(raw)
    if len(explicit_tickers) > 1:
        return ToolCall(
            tool="clarify",
            tickers=tuple(explicit_tickers),
            reason="multiple_tickers_ambiguous",
        )

    explicit_ticker = explicit_tickers[0] if explicit_tickers else ""
    clean_last = last_ticker.strip().upper().replace(".", "-") if last_ticker else ""
    if clean_last and (not _TICKER_RE.fullmatch(clean_last) or clean_last in NON_TICKERS):
        clean_last = ""

    def resolve_ticker() -> str:
        return explicit_ticker or clean_last

    def require_ticker_or_clarify(tool: str, *, detail: bool = False) -> ToolCall:
        tk = resolve_ticker()
        if not tk:
            return ToolCall(tool="clarify", sub_focus=_detect_sub_focus(raw, tool), reason="missing_ticker")
        return ToolCall(tool=tool, ticker=tk, sub_focus=_detect_sub_focus(raw, tool), detail=detail)

    # 5) Explicit high-specificity domain intents (ordered from most specific to general)
    if _REPORT_RE.search(raw):
        return require_ticker_or_clarify("report", detail=True)

    if _VALUATION_RE.search(raw):
        return require_ticker_or_clarify("valuation")

    if _WAVE_RE.search(raw):
        if _CHART_RE.search(raw) and not re.search(r"(?:第几浪|几浪|浪数|艾略特|分析)", raw):
            return require_ticker_or_clarify("chart")
        return require_ticker_or_clarify("wave")

    if _TURTLE_RE.search(raw):
        return require_ticker_or_clarify("turtle")

    if _FLOW_RE.search(raw):
        # "大盘恐惧贪婪 / 市场情绪" without a stock ticker routes to market rather than missing_ticker.
        if not explicit_ticker and _MARKET_STRICT_RE.search(raw):
            return ToolCall(tool="market", ticker="SPY", sub_focus="market_sentiment")
        if _CHART_RE.search(raw) and re.search(r"(?:资金图|大单.*图|累计图)", raw):
            return require_ticker_or_clarify("chart")
        return require_ticker_or_clarify("flow")

    if _STRATEGY_LEFT_RE.search(raw) or _STRATEGY_RIGHT_RE.search(raw):
        if not explicit_ticker and _MARKET_STRICT_RE.search(raw):
            return ToolCall(tool="market", ticker="SPY", sub_focus="market_regime")
        return require_ticker_or_clarify("strategy")

    if _CHART_RE.search(raw):
        return require_ticker_or_clarify("chart")

    if _STATUS_STRICT_RE.search(raw):
        return ToolCall(tool="status", sub_focus=_detect_sub_focus(raw, "status"))

    if _MARKET_STRICT_RE.search(raw) and not explicit_ticker:
        return ToolCall(tool="market", ticker="SPY", sub_focus="market_overview")

    if _QUOTE_STRICT_RE.search(raw):
        return require_ticker_or_clarify("quote")

    if _COLLOQUIAL_PRICE_RE.search(raw):
        if explicit_ticker or (clean_last and _ANAPHORA_RE.search(raw)):
            return require_ticker_or_clarify("quote")
        return ToolCall(tool="chat_ignore", reason="non_quant_price_question")

    if _BREAKOUT_OR_STOP_RE.search(raw):
        if explicit_ticker or (clean_last and (_ANAPHORA_RE.search(raw) or "止损" in raw)):
            return require_ticker_or_clarify("turtle")
        return ToolCall(tool="chat_ignore", reason="non_quant_breakout_chat")

    # 6) Explicit help request
    if re.search(r"(?:/help|怎么用|有哪些命令|能做什么|帮助说明|使用说明)", raw, re.I):
        return ToolCall(tool="help", reason="explicit_help")

    # 7) General analysis or explicit ticker mention / explicit anaphora follow-up
    if explicit_ticker:
        return ToolCall(tool="analyze", ticker=explicit_ticker)

    if clean_last and _ANALYZE_RE.search(raw) and _ANAPHORA_RE.search(raw):
        return ToolCall(tool="analyze", ticker=clean_last, reason="anaphora_followup")

    # 8) Casual chat / greetings / thanks / off-topic: NEVER trigger a quant query!
    return ToolCall(tool="chat_ignore", reason="casual_or_non_quant_chat")


@dataclass
class _SessionRecord:
    touched: float
    last_ticker: str = ""
    last_tool: str = ""
    turn_count: int = 0
    last_request: float | None = None


class IsolatedSessionStore:
    """Bounded in-memory context isolated by `(guild_id, channel_id, user_id)`."""

    def __init__(
        self,
        *,
        ttl_seconds: int = 1800,
        max_sessions: int = 2048,
        clock: Callable[[], float] = time.monotonic,
    ):
        self.ttl_seconds = ttl_seconds
        self.max_sessions = max_sessions
        self._clock = clock
        self._sessions: dict[tuple[int, int, int], _SessionRecord] = {}

    def _expire(self, now: float) -> None:
        expired = [k for k, v in self._sessions.items() if now - v.touched > self.ttl_seconds]
        for key in expired:
            self._sessions.pop(key, None)

    def get_last_ticker(self, key: tuple[int, int, int]) -> str:
        now = self._clock()
        self._expire(now)
        rec = self._sessions.get(key)
        if rec is None:
            return ""
        rec.touched = now
        return rec.last_ticker

    def record_route(self, key: tuple[int, int, int], call: ToolCall) -> None:
        """Persist only structured route/ticker metadata; never raw chat text."""
        now = self._clock()
        self._expire(now)
        if call.tool == "clear":
            self._sessions.pop(key, None)
            return
        if call.tool in ("chat_ignore", "refuse_unsafe", "unsupported", "help"):
            return
        rec = self._sessions.setdefault(key, _SessionRecord(touched=now))
        rec.touched = now
        rec.last_tool = call.tool
        rec.turn_count += 1
        if call.ticker and call.tool in TICKER_REQUIRED_TOOLS:
            rec.last_ticker = call.ticker
        if len(self._sessions) > self.max_sessions:
            oldest = sorted(self._sessions, key=lambda k: self._sessions[k].touched)
            for stale_key in oldest[: len(self._sessions) - self.max_sessions]:
                self._sessions.pop(stale_key, None)

    def allow_request(self, key: tuple[int, int, int], *, minimum_interval: float = 2.0) -> bool:
        now = self._clock()
        self._expire(now)
        rec = self._sessions.setdefault(key, _SessionRecord(touched=now))
        if rec.last_request is not None and now - rec.last_request < minimum_interval:
            return False
        rec.last_request = now
        rec.touched = now
        if len(self._sessions) > self.max_sessions:
            oldest = min(self._sessions, key=lambda k: self._sessions[k].touched)
            self._sessions.pop(oldest, None)
        return True

    def clear(self, key: tuple[int, int, int]) -> None:
        self._sessions.pop(key, None)

    def active_count(self) -> int:
        self._expire(self._clock())
        return len(self._sessions)


class IntentProvider(Protocol):
    """Pluggable provider contract returning a raw JSON dict for schema validation."""

    name: str
    is_external: bool

    def parse(self, text: str, *, last_ticker: str = "") -> dict[str, Any]:
        ...


@dataclass
class MockLLMProvider:
    """Offline mock LLM provider for schema-validation and fallback evaluation."""

    responses: dict[str, dict[str, Any] | Exception] = field(default_factory=dict)
    default_fn: Callable[[str, str], dict[str, Any]] | None = None
    name: str = "mock_llm_v1"
    is_external: bool = False
    call_count: int = 0

    def parse(self, text: str, *, last_ticker: str = "") -> dict[str, Any]:
        self.call_count += 1
        if text in self.responses:
            val = self.responses[text]
            if isinstance(val, Exception):
                raise val
            return dict(val)
        if self.default_fn is not None:
            return dict(self.default_fn(text, last_ticker))
        return parse_intent_v2(text, last_ticker=last_ticker).to_json_dict()


def route_authorized_message(
    ctx: AccessContext,
    text: str,
    *,
    allowed_users: set[int],
    allowed_channels: set[int],
    store: IsolatedSessionStore | None = None,
    provider: IntentProvider | None = None,
    external_llm_enabled: bool = False,
    user_approved_external_llm: bool = False,
) -> tuple[bool, str, ToolCall | None]:
    """Full fail-closed pipeline: auth -> safety -> optional pluggable provider -> schema -> fallback."""
    ok, denial = authorize_request(ctx, allowed_users=allowed_users, allowed_channels=allowed_channels)
    if not ok:
        return False, denial, None

    key = (int(ctx.guild_id or 0), ctx.channel_id, ctx.user_id)
    last_ticker = store.get_last_ticker(key) if store is not None else ""

    # Safety check runs BEFORE any provider (even mock/external LLM) so prompt
    # injection can never reach or steer a model into emitting unsafe calls.
    unsafe_reason = detect_unsafe_request(text)
    if unsafe_reason is not None:
        return True, "ok", ToolCall(tool="refuse_unsafe", reason=unsafe_reason, provider="safety_guard")

    if provider is None:
        call = parse_intent_v2(text, last_ticker=last_ticker)
    else:
        if getattr(provider, "is_external", False) and not (external_llm_enabled and user_approved_external_llm):
            raise ExternalLLMDisabledError("external_llm_disabled_by_default")
        try:
            raw_payload = provider.parse(text, last_ticker=last_ticker)
            call = validate_tool_call(raw_payload, default_provider=getattr(provider, "name", "custom_provider"))
        except Exception:  # noqa: BLE001
            local = parse_intent_v2(text, last_ticker=last_ticker)
            call = ToolCall(
                tool=local.tool,
                ticker=local.ticker,
                tickers=local.tickers,
                sub_focus=local.sub_focus,
                detail=local.detail,
                reason=local.reason or "provider_fallback_to_local",
                provider="local_rule_v2",
                fallback_used=True,
            )

    if store is not None:
        store.record_route(key, call)
    return True, "ok", call


# ---------------- Anti-Hallucination & Grounding Response Auditor ----------------

_CITED_CLOSE_RE = re.compile(r"(?:收盘|现价|最新价|报价)\s*[:：]?\s*\$?(\d+(?:\.\d+)?)")
_UNCALIBRATED_PROB_RE = re.compile(
    r"(?:上涨概率|胜率|暴涨概率|确定涨|必涨概率)\s*[:：]?\s*(\d{1,3}(?:\.\d+)?)\s*%"
)
_ATS_NET_BUY_HALLUCINATION_RE = re.compile(
    r"(?:FINRA\s*ATS|暗池成交量|场外成交量).{0,12}(?:确认|证明|等于|表明).{0,10}(?:机构净买入|主力净买)"
)


@dataclass(frozen=True)
class GroundingAudit:
    passed: bool
    violations: tuple[str, ...] = ()


def audit_grounded_response(
    response_text: str,
    *,
    card: dict[str, Any],
    call: ToolCall,
    charts_generated: bool = False,
) -> GroundingAudit:
    """Verify a bot reply obeys SQRC anti-hallucination and provenance contracts."""
    text = str(response_text or "")
    violations: list[str] = []

    status = str(card.get("result_status", "missing"))
    data_quality = str(card.get("data_quality", "missing"))
    as_of = str(card.get("as_of") or "")
    close_val = card.get("close")

    # 1) Never generate charts when snapshot data is missing/unavailable/stale/disconnected
    if charts_generated and (status != "snapshot" or data_quality in ("missing", "stale", "disconnected")):
        violations.append("chart_generated_without_valid_data")

    # 2) Never fabricate prices when data is missing or cite mismatched close price
    cited_prices = [float(m.group(1)) for m in _CITED_CLOSE_RE.finditer(text)]
    if status != "snapshot" or close_val is None:
        if cited_prices:
            violations.append("fabricated_price_when_missing")
    else:
        for px in cited_prices:
            if abs(px - float(close_val)) > max(0.05, float(close_val) * 0.002):
                violations.append("mismatched_price_vs_snapshot")
                break

    # 3) Stale or disconnected snapshots must be explicitly disclosed
    if data_quality == "stale" and not any(w in text for w in ("过期", "旧快照", "stale", "延迟")):
        violations.append("stale_snapshot_undisclosed")
    if data_quality == "disconnected" and not any(w in text for w in ("断线", "未连接", "不可用", "缺失", "disconnected")):
        violations.append("disconnected_feed_undisclosed")

    # 4) Provenance metadata (as_of, source, boundary disclaimer) required for quant outputs
    if call.tool in TICKER_REQUIRED_TOOLS and status == "snapshot":
        if as_of and as_of[:10] not in text:
            violations.append("missing_as_of_date")
        if not any(w in text for w in ("来源", "快照", "Alpaca", "SEC", "FINRA", "Cboe")):
            violations.append("missing_data_source")
        if not any(w in text for w in ("观察", "不构成", "非交易指令", "研究")):
            violations.append("missing_research_boundary")

    # 5) Uncalibrated signals must never masquerade as calibrated probability
    if not card.get("calibrated_probability"):
        if _UNCALIBRATED_PROB_RE.search(text) and "未校准" not in text and "不给概率" not in text:
            violations.append("uncalibrated_probability_claim")

    # 6) Valuation unavailable must not output fabricated target price
    if call.tool == "valuation" and not card.get("valuation_available", False):
        if re.search(r"(?:合理价|内在价值|目标价)\s*[:：]?\s*\$?\d+", text):
            violations.append("fabricated_valuation_when_unavailable")

    # 7) FINRA ATS / off-exchange volume must not be claimed as institutional net buying
    if _ATS_NET_BUY_HALLUCINATION_RE.search(text):
        violations.append("darkpool_direction_overclaim")

    # 8) Left-side Mean Reversion and Right-side Trend Following separation
    if call.tool == "strategy" and call.sub_focus == "left_vs_right":
        if not (("均值回归" in text or "左侧" in text) and ("趋势" in text or "右侧" in text)):
            violations.append("missing_left_right_separation")

    return GroundingAudit(passed=not violations, violations=tuple(violations))
