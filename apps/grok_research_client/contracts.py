"""Tool contracts this client is allowed to call.

Bot tool names follow issue #145. Data tool names follow issue #152 / the
unmerged data MCP proposal. Neither service is a production dependency.
Tools that are not in these tables are refused, not invented.
"""

from __future__ import annotations

BOT_TOOLS: dict[str, dict[str, str]] = {
    "get_status": {},
    "get_quote": {"symbol": "string"},
    "analyze_stock": {"symbol": "string"},
    "get_elliott_wave": {"symbol": "string"},
    "get_turtle_signal": {"symbol": "string"},
    "get_main_force_flow": {"symbol": "string"},
    "get_report": {"symbol": "string"},
    "list_watchlist": {},
    "get_alerts": {},
}

DATA_TOOLS: dict[str, dict[str, str]] = {
    "quote": {"ticker": "string"},
    "ohlcv": {"ticker": "string", "limit": "integer"},
    "option_chain": {"ticker": "string"},
    "data_status": {"ticker": "string"},
    "flow": {"ticker": "string"},
    "fundamentals": {"ticker": "string"},
    "market_context": {"ticker": "string"},
}

DENIED_TOOLS = frozenset({
    "place_order",
    "cancel_order",
    "submit_order",
    "trade",
    "modify_weights",
    "update_weights",
    "set_weights",
    "read_secret",
    "get_secret",
    "shell",
    "exec",
    "fetch_url",
    "write_file",
    "read_file",
    "send_message",
    "post_message",
})

# Reviewed read-only contracts. Timeframe is intentionally not an argument:
# #145 tools and #159 sqrc-data-2 quote/ohlcv do not accept one. The client
# must say so instead of pretending a weekly run happened.
DATA_SCHEMA = "sqrc-data-2"
BOT_SCHEMA = "sqrc-bot-readonly-1"
DEPENDENCIES = (
    {
        "capability": "mean_reversion",
        "owner": "Codex / issue #145",
        "need": "只读左侧信号。必须带模型版本、as_of、校准标记。未校准不得返回概率。",
    },
    {
        "capability": "trend_following",
        "owner": "Codex / issue #145",
        "need": "只读右侧信号。口径同左侧，本端不另写数学。",
    },
    {
        "capability": "valuation",
        "owner": "issue #149",
        "need": "PE / PEG / DCF 只读结果。本端不计算、不显示未审核估值。",
    },
    {
        "capability": "option_blocks",
        "owner": "issue #152",
        "need": "合规大单明细。期权链成交量不能当作大单。",
    },
    {
        "capability": "dark_pool_prints",
        "owner": "issue #152 / issue #154",
        "need": "逐笔合规标记。没有逐笔时不得推断机构净流入。本端不采集。",
    },
    {
        "capability": "archive_report_id",
        "owner": "既有归档服务（不在本任务发送）",
        "need": "归档成功时返回 archive_report_id 与 archive_authorized=true。",
    },
    {
        "capability": "authorized_news_payload",
        "owner": "现有新闻数据许可",
        "need": "已授权载荷内的发布时间、事件时间、来源。不新增抓取。",
    },
)

PROTOCOL_VERSION = "2026-07-28"
MCP_PATH = "/mcp"
