"""Chinese report text built only from tool payloads."""

from __future__ import annotations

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
}


def section_titles() -> tuple[str, ...]:
    return _SECTIONS


def authorized_archive_id(results: list[dict]) -> str | None:
    for row in results:
        if row.get("archive_authorized") is True and isinstance(row.get("archive_report_id"), str):
            ident = row["archive_report_id"].strip()
            if ident:
                return ident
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
) -> str:
    lines = [
        "SQRC 研究指挥（客户端）",
        f"证据：{_evidence_label(evidence)}",
        f"请求编号：{request_id}",
        f"标的：{('、'.join(tickers) if tickers else '未指定')}",
        f"周期：{timeframe}",
        "声明：研究观察，不是买卖指令。本端不下单，也不改正式模型权重。",
    ]
    if duplicate:
        lines.append("（重复请求，未再次调用模型）")
    lines.append("")
    lines.append("## 数据质量")
    lines.extend(_quality(results))
    lines.append("")
    lines.append("## 技术")
    lines.extend(_technical(results))
    lines.append("")
    lines.append("## 资金")
    lines.extend(_flow(results))
    lines.append("")
    lines.append("## 期权与暗池")
    lines.extend(_options(results))
    lines.append("")
    lines.append("## 情绪")
    lines.extend(_sentiment(results))
    lines.append("")
    lines.append("## 估值")
    lines.append("估值（PE / PEG / DCF）属于 #149。本端不计算，也不转发未审核的估值数字。")
    lines.append("")
    lines.append("## 左侧与右侧")
    lines.extend(_sides(kind, results))
    lines.append("")
    lines.append("## 新闻与事件")
    lines.extend(_news(results))
    lines.append("")
    lines.append("## 归档")
    lines.extend(_archive(wants_archive, archive_id))
    lines.append("")
    lines.append("## 限制")
    lines.append(_limits(kind))
    lines.append("上涨概率、下跌概率：" + _probability(results))
    lines.append("")
    lines.append("## 模型记录")
    lines.append(_models(results, request_id, evidence))
    return "\n".join(lines)


def _evidence_label(evidence: str) -> str:
    return {
        "not_connected": "未接通。不是真实联机证据。",
        "mock": "mock。不是真实联机证据。",
        "live": "live。仅当授权主机实际返回时才会出现。",
        "dependency": "未调用远端。该能力还没有已审核接口。",
        "refused": "已拒绝，未调用工具。",
    }.get(evidence, evidence)


def _reason(row: dict) -> str:
    code = row.get("reason")
    if not code:
        return "无"
    return _REASON.get(str(code), str(code))


def _quality(results: list[dict]) -> list[str]:
    if not results:
        return ["没有工具结果。不能标成实时。"]
    rows = []
    for row in results:
        rows.append(
            f"{row.get('endpoint')}.{row.get('tool')} | {row.get('status')} | "
            f"来源 {row.get('source') or '无'} | 截至 {row.get('as_of') or '无'} | "
            f"{_fresh(row)} | 覆盖 {row.get('coverage') if row.get('coverage') is not None else '无'} | "
            f"原因 {_reason(row)}"
        )
    return rows


def _fresh(row: dict) -> str:
    flags = row.get("license_flags") or []
    if row.get("market_open") is True and row.get("freshness") == "realtime" and "realtime_authorized" in flags:
        return "新鲜度 已授权实时"
    bits = ["不是实时"]
    if row.get("market_open") is False or row.get("market_session") in {"closed", "holiday"}:
        bits.append("休市")
    if row.get("freshness"):
        bits.append(str(row["freshness"]))
    if row.get("quality"):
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
        if not row.get("ok"):
            lines.append(f"{row.get('symbol') or '—'} {row.get('tool')} 不可用（{_reason(row)}）。")
            continue
        data = _data(row)
        symbol = row.get("symbol") or "—"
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
        methods = data.get("methods")
        if isinstance(methods, dict):
            for name, text in methods.items():
                if isinstance(text, str) and text:
                    lines.append(f"服务端观察 {name}：{text}")
    if not lines:
        return ["技术读数不可用，本端不生成指标。"]
    return lines


def _flow(results: list[dict]) -> list[str]:
    lines = []
    seen = False
    for row in results:
        if row.get("tool") not in {"get_main_force_flow", "flow", "analyze_stock"}:
            continue
        seen = True
        data = _data(row)
        if not row.get("ok"):
            lines.append(f"资金不可用（{_reason(row)}）。缺少逐笔时不推断机构净流入。")
            continue
        if data.get("prints_available") is not True:
            lines.append("缺少逐笔合规数据，不推断机构净流入。")
            continue
        bits = [f"{name} {data[name]}" for name in _FLOW_FIELDS if name in data]
        lines.append("逐笔合规资金：" + ("；".join(bits) if bits else "服务端未给字段。"))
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
        data = _data(row)
        if not row.get("ok"):
            lines.append(f"期权不可用（{_reason(row)}）。期权链成交量不能当作大单。")
            continue
        if data.get("block_prints") is not True:
            lines.append("未返回合规期权大单。期权链成交量不能当作大单。")
            continue
        lines.append(
            f"合规期权大单笔数 {data.get('block_count', '未给')}，方向 {data.get('block_side', '未给')}。"
        )
    if not seen:
        lines.append("本次未返回期权链。期权链成交量不能当作大单。")
    return lines


def _sentiment(results: list[dict]) -> list[str]:
    lines = []
    for row in results:
        data = _data(row)
        if "sentiment_score" in data or "sentiment_label" in data:
            lines.append(
                f"情绪 {data.get('sentiment_score', '无')}（{data.get('sentiment_label', '无标签')}），"
                f"截至 {row.get('as_of') or '无'}。"
            )
    if not lines:
        return ["情绪读数不可用，不补造。"]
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
        if isinstance(note, str) and note:
            lines.append(f"服务端原文：{note}")
    return lines


def _news(results: list[dict]) -> list[str]:
    adapted = []
    for row in results:
        if row.get("events"):
            adapted.append(adapt_events(row.get("events"), row.get("license_flags")))
    if not adapted:
        return ["没有已授权的新闻载荷。不新增抓取，也不重复发送预警。"]
    lines = []
    for block in adapted:
        if block["status"] != "ok":
            extra = f"，已隐藏 {block['count_withheld']} 条" if block["count_withheld"] else ""
            lines.append(f"新闻不可用（{block['reason']}{extra}）。")
            continue
        for item in block["items"]:
            event_time = item["event_time"] or "事件时间缺失，不把发布时间当成事件时间"
            published = item["published_at"] or "发布时间缺失"
            lines.append(
                f"{item['source']} / {item['title']} / 发布 {published} / 事件 {event_time} / 可信度 {item['trust']}"
            )
    return lines


def _archive(wants_archive: bool, archive_id: str | None) -> list[str]:
    if archive_id:
        lines = [f"已授权归档编号：{archive_id}。本端只核对编号，没有代发消息。"]
    else:
        lines = ["未确认归档。没有已授权归档服务返回的报告编号。"]
    if wants_archive:
        lines.append("收到归档或频道请求，但本端不直接发送。请走既有归档服务。")
    return lines


def _limits(kind: str) -> str:
    base = "缺数据保持缺失。休市或日线快照都不能写成实时。失效条件只转述服务端原文。"
    if kind == "valuation":
        return base + " 估值等待 #149。"
    if kind == "news":
        return base + " 新闻只适配已有载荷。"
    return base


def _probability(results: list[dict]) -> str:
    for row in results:
        data = _data(row)
        up = data.get("up_probability")
        down = data.get("down_probability")
        if up is None and down is None:
            continue
        calibrated = (
            data.get("probability_calibrated") is True
            and isinstance(data.get("calibration_method"), str)
            and bool(data.get("calibration_method"))
            and isinstance(data.get("sample_size"), int)
            and data["sample_size"] > 0
            and _unit(up)
            and _unit(down)
        )
        if calibrated:
            return (
                f"{up} / {down}。方法 {data['calibration_method']}，样本 {data['sample_size']}。"
                "这是模型服务给出的已校准值，本端未改写。"
            )
        return "载荷中的概率未经校准，已丢弃，本端不估算。"
    return "未提供已校准结果，本端不估算。"


def _unit(value) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and 0.0 <= float(value) <= 1.0


def _models(results: list[dict], request_id: str, evidence: str) -> str:
    if not results:
        versions = "无"
        stamps = "无"
    else:
        versions = "、".join(str(row.get("model_version") or "未提供") for row in results)
        stamps = "、".join(str(row.get("as_of") or "无") for row in results)
    return (
        f"请求 {request_id}；证据 {evidence}；模型版本 {versions}；数据时点 {stamps}。"
        "改进建议须审核人员批准后才能更新，本端不能写权重。"
    )
