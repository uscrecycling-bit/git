"""Chinese report text built only from tool payloads."""

from __future__ import annotations

import re

from .evidence import claim_realtime, finite_number
from .news import adapt_events

_SECTIONS = (
    "数据质量",
    "技术",
    "资金",
    "期权与暗池",
    "情绪",
    "估值",
    "左侧与右侧",
    "新闻与事件",
    "信号与风险",
    "归档",
    "限制",
    "模型记录",
)

_FLOW_FIELDS = ("主动净流入", "大单净买", "特大单净买")
_TECH_FIELDS = (
    ("close", "收盘"),
    ("support", "支撑"),
    ("resistance", "阻力"),
    ("volume_spike", "爆量"),
    ("pullback", "回踩"),
)
_MASTERS = (
    ("威科夫", ("Wyckoff", "威科夫")),
    ("欧奈尔", ("ONeil", "O'Neil", "欧奈尔", "CANSLIM")),
    ("温斯坦", ("Weinstein", "温斯坦")),
    ("米勒维尼", ("Minervini", "米勒维尼")),
    ("墨菲", ("Murphy", "墨菲")),
)
_TF_NAME = {"1w": "周线", "1mo": "月线", "60m": "60分钟", "1d": "日线"}
_ARCHIVE_ID = re.compile(r"[A-Za-z0-9._:-]{1,64}")

_REASON = {
    "mcp_not_connected": "未接通",
    "service_disconnected": "服务断开",
    "timeout": "超时",
    "unauthorized": "无权限",
    "missing": "缺失",
    "mock_missing": "缺失",
    "rate_limited": "限频",
    "handler_error": "服务异常",
    "tool_not_authorized": "工具未授权",
    "unexpected_tool_argument": "参数未授权",
    "argument_value_rejected": "参数已拒绝",
    "live_not_authorized": "实时联机未授权",
    "live_host_not_authorized": "主机未授权",
    "live_transport_not_configured": "真实传输未配置",
    "rpc_error": "响应标明失败",
    "rpc_id_mismatch": "响应编号不一致",
    "symbol_mismatch": "标的与请求不一致",
    "symbol_missing": "结果没有可核验的标的",
    "request_id_collision": "请求编号冲突",
    "not_ok": "结果未成功",
    "malformed_result": "结果格式无效",
}


def section_titles() -> tuple[str, ...]:
    return _SECTIONS


def authorized_archive_id(results: list[dict], tickers: list[str] | None = None) -> str | None:
    for row in results:
        if row.get("evidence") != "live" or row.get("ok") is not True:
            continue
        if row.get("archive_authorized") is not True:
            continue
        ident = row.get("archive_report_id")
        if not isinstance(ident, str) or not _ARCHIVE_ID.fullmatch(ident.strip()):
            continue
        symbol = row.get("symbol")
        if tickers and symbol and symbol not in tickers:
            continue
        if not isinstance(row.get("request_id"), str) or not row.get("request_id"):
            continue
        return ident.strip()
    return None


def render_report(
    *,
    kind: str,
    tickers: list[str],
    timeframe: str,
    request_id: str,
    evidence: str,
    results: list[dict],
    wants_archive: bool,
    duplicate: bool,
    archive_id: str | None,
    timeframe_requested: str | None = None,
    timeframe_sent: bool = False,
    kinds: list[str] | None = None,
) -> str:
    scoped = _scoped(results, tickers)
    lines = [
        "SQRC 研究指挥（客户端）",
        f"证据：{_evidence_label(evidence)}",
        f"请求编号：{request_id}",
        f"标的：{('、'.join(tickers) if tickers else '未指定')}",
        _timeframe_line(timeframe, timeframe_requested, timeframe_sent, scoped),
        "声明：研究观察，不是买卖指令。本端不下单，也不改正式模型权重。",
    ]
    lines.extend(_called_models(scoped, kinds or [kind]))
    if duplicate:
        lines.append("（重复请求，未再次调用模型）")
    lines.append("")
    lines.append("## 数据质量")
    lines.extend(_quality(scoped))
    lines.append("")
    lines.append("## 技术")
    lines.extend(_technical(scoped))
    lines.append("")
    lines.append("## 资金")
    lines.extend(_flow(scoped))
    lines.append("")
    lines.append("## 期权与暗池")
    lines.extend(_options(scoped))
    lines.append("")
    lines.append("## 情绪")
    lines.extend(_sentiment(scoped))
    lines.append("")
    lines.append("## 估值")
    lines.extend(_valuation(scoped))
    lines.append("")
    lines.append("## 左侧与右侧")
    lines.extend(_sides(kind, scoped))
    lines.append("")
    lines.append("## 新闻与事件")
    lines.extend(_news(scoped, tickers))
    lines.append("")
    lines.append("## 信号与风险")
    lines.extend(_risk(scoped))
    lines.append("")
    lines.append("## 归档")
    lines.extend(_archive(wants_archive, archive_id, scoped))
    lines.append("")
    lines.append("## 限制")
    lines.append(_limits(kind))
    lines.append("上涨概率、下跌概率：" + _probability(scoped))
    lines.append("")
    lines.append("## 模型记录")
    lines.append(_models(scoped, request_id, evidence))
    return "\n".join(lines)


def _scoped(results: list[dict], tickers: list[str]) -> list[dict]:
    if not tickers:
        return list(results)
    kept = []
    for row in results:
        symbol = row.get("symbol")
        if symbol and symbol not in tickers:
            continue
        kept.append(row)
    return kept


def _timeframe_line(timeframe: str, requested: str | None, sent: bool, results: list[dict]) -> str:
    actual = sorted({row.get("frequency") for row in results if isinstance(row.get("frequency"), str)})
    actual_text = "、".join(actual) if actual else "工具未返回频率"
    if requested and not sent:
        name = _TF_NAME.get(requested, requested)
        return (
            f"周期：用户要求{name}，已审核工具没有周期参数，不能标成{name}分析。"
            f"实际频率：{actual_text}。"
        )
    return f"周期：{timeframe}。实际频率：{actual_text}。"


def _evidence_label(evidence: str) -> str:
    return {
        "not_connected": "未接通。不是真实联机证据。",
        "mock": "mock。不是真实联机证据。",
        "live": "live。仅当授权主机实际返回成功结果时才会出现。",
        "mixed": "来源混合。每一条单独标证据，不能把模拟或失败写成实时。",
        "dependency": "未调用远端。该能力还没有已审核接口。",
        "refused": "已拒绝，未调用工具。",
    }.get(evidence, evidence)


def _reason(row: dict) -> str:
    code = row.get("reason")
    if not code:
        return "无"
    return _REASON.get(str(code), str(code))


def _called_models(results: list[dict], kinds: list[str]) -> list[str]:
    tools: list[str] = []
    for row in results:
        tool = row.get("tool")
        if isinstance(tool, str) and tool not in tools:
            tools.append(tool)
    lines = ["已调用：" + ("、".join(tools) if tools else "无")]
    missing = [
        label for name, label in (
            ("mean_reversion", "左侧均值回归"),
            ("trend", "右侧趋势跟踪"),
            ("valuation", "估值"),
            ("news", "新闻"),
        )
        if name in kinds
    ]
    if missing:
        lines.append("没有已审核工具，本端不计算：" + "、".join(missing))
    return lines


def _quality(results: list[dict]) -> list[str]:
    if not results:
        return ["没有工具结果。不能标成实时。"]
    rows = []
    for row in results:
        rows.append(
            f"{row.get('symbol') or '—'} {row.get('endpoint')}.{row.get('tool')} | "
            f"证据 {row.get('evidence')} | {row.get('status')} | "
            f"来源 {row.get('source') or '无'} | 截至 {row.get('as_of') or '无'} | "
            f"契约 {row.get('schema_version') or row.get('contract') or '无'} | "
            f"{_fresh(row)} | 覆盖 {row.get('coverage') if row.get('coverage') is not None else '无'} | "
            f"原因 {_reason(row)}"
        )
    return rows


def _fresh(row: dict) -> str:
    if claim_realtime(row):
        return "新鲜度 已授权实时"
    bits = ["不是实时"]
    if row.get("evidence") == "mock":
        bits.append("模拟")
    if row.get("market_open") is False or row.get("market_session") in {"closed", "holiday", "closed_daily_snapshot"}:
        bits.append("休市或快照")
    if row.get("freshness"):
        bits.append(str(row["freshness"]))
    if row.get("quality") and row.get("quality") != row.get("freshness"):
        bits.append(str(row["quality"]))
    return "新鲜度 " + "，".join(bits)


def _data(row: dict) -> dict:
    data = row.get("data")
    return data if isinstance(data, dict) else {}


def _technical(results: list[dict]) -> list[str]:
    lines = []
    for row in results:
        if row.get("tool") not in {
            "analyze_stock", "get_quote", "quote", "get_report",
            "get_elliott_wave", "get_turtle_signal",
        }:
            continue
        symbol = row.get("symbol") or "—"
        if not row.get("ok"):
            lines.append(f"{symbol} {row.get('tool')} 不可用（{_reason(row)}）。")
            continue
        data = _data(row)
        bits = []
        for key, label in _TECH_FIELDS:
            if key in data and isinstance(data[key], (int, float, str)) and not isinstance(data[key], bool):
                bits.append(f"{label} {data[key]}")
        if data.get("bottom_confirmed") is True:
            bits.append("底部确认：服务端标记为真")
        elif "bottom_confirmed" in data:
            bits.append("底部确认：服务端未确认")
        if data.get("top_confirmed") is True:
            bits.append("顶部确认：服务端标记为真")
        elif "top_confirmed" in data:
            bits.append("顶部确认：服务端未确认")
        if row.get("tool") == "get_elliott_wave":
            label = data.get("label") or "无标签"
            lines.append(
                f"{symbol} 波浪 {label}，方向 {data.get('direction') or '无'}，"
                f"暂定={data.get('provisional', True)}。未验证信号保持观察，不转成概率或买卖指令。"
            )
        elif row.get("tool") == "get_turtle_signal":
            lines.append(
                f"{symbol} 海龟事件 {data.get('event') or '无新事件'}，"
                f"方向读数 {data.get('direction') or '无'}（来自模型服务，不是指令）。"
            )
        elif bits:
            lines.append(f"{symbol} " + "；".join(str(bit) for bit in bits) + f"。{_fresh(row)}。")
        else:
            lines.append(f"{symbol} 技术字段不足，不补造。")
        methods = data.get("methods") if isinstance(data.get("methods"), dict) else {}
        for name, text in methods.items():
            if isinstance(text, str) and text:
                lines.append(f"服务端观察 {name}：{text}")
        lines.extend(_masters(symbol, methods))
    if not any(row.get("tool") == "get_elliott_wave" for row in results):
        lines.append("波浪：本次未返回，不编造浪型。")
    if not any(row.get("tool") == "get_turtle_signal" for row in results):
        lines.append("海龟：本次未返回，不编造突破。")
    if not lines:
        return ["技术读数不可用，本端不生成指标。"]
    return lines


def _masters(symbol: str, methods: dict) -> list[str]:
    lines = []
    for label, keys in _MASTERS:
        text = None
        for key in keys:
            if isinstance(methods.get(key), str) and methods[key]:
                text = methods[key]
                break
        if text:
            lines.append(f"{symbol} {label}：{text}")
        else:
            lines.append(f"{symbol} {label}：未返回，不编造。")
    return lines


def _flow(results: list[dict]) -> list[str]:
    lines = []
    seen = False
    for row in results:
        if row.get("tool") not in {"get_main_force_flow", "flow", "analyze_stock"}:
            continue
        seen = True
        symbol = row.get("symbol") or "—"
        data = _data(row)
        if not row.get("ok"):
            lines.append(f"{symbol} 资金不可用（{_reason(row)}）。缺少逐笔时不推断机构净流入。")
            continue
        if data.get("prints_available") is not True:
            lines.append(f"{symbol} 缺少逐笔合规数据，不推断机构净流入。")
            continue
        bits = [f"{name} {data[name]}" for name in _FLOW_FIELDS if name in data]
        lines.append(f"{symbol} 逐笔合规资金：" + ("；".join(bits) if bits else "服务端未给字段。"))
    if not seen:
        lines.append("本次未返回资金结果。缺少逐笔时不推断机构净流入。")
    return lines


def _options(results: list[dict]) -> list[str]:
    lines = []
    seen = False
    for row in results:
        if row.get("tool") != "option_chain":
            continue
        seen = True
        symbol = row.get("symbol") or "—"
        data = _data(row)
        if not row.get("ok"):
            lines.append(f"{symbol} 期权不可用（{_reason(row)}）。期权链成交量不能当作大单。")
            continue
        if data.get("block_prints") is not True:
            lines.append(f"{symbol} 未返回合规期权大单。期权链成交量不能当作大单。")
            continue
        lines.append(
            f"{symbol} 合规期权大单笔数 {data.get('block_count', '未给')}，方向 {data.get('block_side', '未给')}。"
        )
    if not seen:
        lines.append("本次未返回期权链。期权链成交量不能当作大单。暗池未返回时不编造。")
    return lines


def _sentiment(results: list[dict]) -> list[str]:
    lines = []
    for row in results:
        if row.get("ok") is not True:
            continue
        data = _data(row)
        if "sentiment_score" in data or "sentiment_label" in data:
            lines.append(
                f"{row.get('symbol') or '—'} 情绪 {data.get('sentiment_score', '无')}（{data.get('sentiment_label', '无标签')}），"
                f"截至 {row.get('as_of') or '无'}。"
            )
    if not lines:
        return ["情绪读数不可用，不补造。"]
    return lines


def _valuation(results: list[dict]) -> list[str]:
    lines = ["估值（PE / PEG / DCF）属于 #149。本端不计算。未审核数字不转发。"]
    for row in results:
        if row.get("ok") is not True:
            continue
        block = _data(row).get("valuation")
        if not isinstance(block, dict) or block.get("reviewed") is not True:
            continue
        if not isinstance(row.get("model_version"), str) or not row.get("model_version"):
            continue
        bits = []
        for key, label in (("pe", "PE"), ("peg", "PEG"), ("dcf", "DCF")):
            number = finite_number(block.get(key))
            if number is not None:
                bits.append(f"{label} {number}")
        if bits:
            lines.append(
                f"{row.get('symbol') or '—'} 已审核估值：" + "；".join(bits)
                + f"。模型 {row.get('model_version')}。"
            )
    return lines


def _sides(kind: str, results: list[dict]) -> list[str]:
    lines = [
        "左侧 Mean Reversion：没有已审核的只读工具（需求已记给 #145）。本端不计算。",
        "右侧 Trend Following：没有已审核的只读工具（需求已记给 #145）。本端不计算。",
    ]
    if kind in {"mean_reversion", "trend"}:
        lines.append("本次意图需要上述信号，因此整节保持不可用，不拿别的指标代替。")
    for row in results:
        data = _data(row)
        note = data.get("signal_note")
        if row.get("ok") is True and isinstance(note, str) and note:
            lines.append(f"{row.get('symbol') or '—'} 服务端原文：{note}")
    return lines


def _news(results: list[dict], tickers: list[str]) -> list[str]:
    adapted = []
    for row in results:
        if not row.get("events"):
            continue
        symbol = row.get("symbol")
        if tickers and symbol and symbol not in tickers:
            continue
        if row.get("ok") is not True:
            continue
        adapted.append((symbol, adapt_events(row.get("events"), row.get("license_flags"))))
    if not adapted:
        return ["没有已授权的新闻载荷。不复用其他标的，也不新增抓取。"]
    lines = []
    for symbol, block in adapted:
        prefix = f"{symbol} " if symbol else ""
        if block["status"] != "ok":
            extra = f"，已隐藏 {block['count_withheld']} 条" if block["count_withheld"] else ""
            lines.append(f"{prefix}新闻不可用（{block['reason']}{extra}）。")
            continue
        for item in block["items"]:
            event_time = item["event_time"] or "事件时间缺失，不把发布时间当成事件时间"
            published = item["published_at"] or "发布时间缺失"
            lines.append(
                f"{prefix}{item['source']} / {item['title']} / 发布 {published} / 事件 {event_time} / 可信度 {item['trust']}"
            )
    return lines


def _risk(results: list[dict]) -> list[str]:
    lines = []
    for row in results:
        if row.get("ok") is not True:
            continue
        data = _data(row)
        symbol = row.get("symbol") or "—"
        strength = data.get("signal_strength")
        if isinstance(strength, str) and strength:
            lines.append(f"{symbol} 信号强度（服务端原文）：{strength}")
        invalidation = data.get("invalidation")
        if isinstance(invalidation, str) and invalidation:
            lines.append(f"{symbol} 失效条件：{invalidation}")
    if not lines:
        return ["信号强度和失效条件未返回。不补造，也不用第一只股票代表其余标的。"]
    return lines


def _archive(wants_archive: bool, archive_id: str | None, results: list[dict]) -> list[str]:
    if archive_id:
        lines = [f"已授权归档编号：{archive_id}。本端只核对编号，没有代发消息。"]
    else:
        leaked = [
            row.get("archive_report_id")
            for row in results
            if isinstance(row.get("archive_report_id"), str) and row.get("evidence") != "live"
        ]
        if leaked:
            lines = ["返回了归档编号，但证据不是已授权的真实归档服务，不能标成已授权归档。"]
        else:
            lines = ["未确认归档。没有已授权归档服务返回的报告编号。"]
    if wants_archive:
        lines.append("收到归档或频道请求，但本端不直接发送。请走既有归档服务。")
    return lines


def _limits(kind: str) -> str:
    base = (
        "缺数据保持缺失。模拟、失败、未授权和休市快照都不能标成实时。"
        "Grok 只做中文编排和调用已审核模型；数据中心归 #159，常驻在线归 Codex。两者未接通时保持不可用。"
    )
    if kind == "valuation":
        return base + " 估值等待 #149。"
    if kind == "news":
        return base + " 新闻只适配已有载荷，且不复用上一只股票。"
    return base


def _probability(results: list[dict]) -> str:
    lines = []
    for row in results:
        data = _data(row)
        if "up_probability" not in data and "down_probability" not in data:
            continue
        symbol = row.get("symbol") or "—"
        if not _calibrated(row, data):
            lines.append(f"{symbol} 未经校准或结果无效，已丢弃，本端不估算。")
            continue
        horizon = data.get("horizon") if isinstance(data.get("horizon"), str) and data.get("horizon") else "未提供"
        lines.append(
            f"{symbol} 上涨 {data['up_probability']} / 下跌 {data['down_probability']}。"
            f"方法 {data['calibration_method']}，样本 {data['sample_size']}，"
            f"模型 {row.get('model_version')}，期限 {horizon}。证据 {row.get('evidence')}。"
            "这是载荷原值，本端未改写。"
        )
    if not lines:
        return "未提供已校准结果，本端不估算。"
    return " ".join(lines)


def _calibrated(row: dict, data: dict) -> bool:
    if row.get("ok") is not True:
        return False
    if row.get("evidence") not in {"mock", "live"}:
        return False
    if not isinstance(row.get("model_version"), str) or not row.get("model_version"):
        return False
    if data.get("probability_calibrated") is not True:
        return False
    method = data.get("calibration_method")
    if not isinstance(method, str) or not method:
        return False
    sample = data.get("sample_size")
    if type(sample) is not int or sample <= 0:
        return False
    up = finite_number(data.get("up_probability"))
    down = finite_number(data.get("down_probability"))
    if up is None or down is None or up < 0 or down < 0 or up + down > 1.0000001:
        return False
    return True


def _models(results: list[dict], request_id: str, evidence: str) -> str:
    if not results:
        versions = "无"
        stamps = "无"
    else:
        versions = "、".join(
            f"{row.get('symbol') or '—'}:{row.get('model_version') or '未提供'}" for row in results
        )
        stamps = "、".join(
            f"{row.get('symbol') or '—'}:{row.get('as_of') or '无'}" for row in results
        )
    return (
        f"请求 {request_id}；证据 {evidence}；模型版本 {versions}；数据时点 {stamps}。"
        "改进建议须审核人员批准后才能更新，本端不能写权重。"
    )
