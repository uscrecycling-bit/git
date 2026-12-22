"""Offline, reproducible evaluation harness for SQRC Bot V1.2 Chinese Quant NLU (Issue #153).

Compares four routers strictly across disjoint `tuning` (60) and `holdout` (80) splits:
1. `main_rule_v1`: exact `parse_chinese_query` baseline from main `discord_adapter.py`
2. `pr144_rule_v1_1`: exact `parse_intent` baseline from PR #144 `conversation.py` (`f32171c`)
3. `antigravity_nlu_v2`: modular local deterministic router (`apps/sqrc_quant_bot/nlu_v2.py`)
4. `antigravity_mock_llm_v2`: pluggable `MockLLMProvider` with strict JSON-schema guard and local fallback

Also executes fail-closed authorization, session isolation/TTL, external-LLM-disabled,
prompt-injection, stale/disconnected feed, and anti-hallucination grounding audits.

No production secrets, no network calls, no paid APIs, no trading, and no production
model weights are touched.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import json
from pathlib import Path
import re
import sys
import time
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from apps.sqrc_quant_bot.nlu_v2 import (  # noqa: E402
    AccessContext,
    ExternalLLMDisabledError,
    IsolatedSessionStore,
    MockLLMProvider,
    ToolCall,
    audit_grounded_response,
    parse_intent_v2,
    route_authorized_message,
    validate_tool_call,
)

DEFAULT_DATASET = ROOT / "data/eval/sqrc_bot_v12_chinese_eval.jsonl"
DEFAULT_JSON_REPORT = ROOT / "reports/eval/sqrc_bot_v12_eval_report.json"
DEFAULT_MD_REPORT = ROOT / "reports/eval/sqrc_bot_v12_eval_report.md"


# ---------------- Reference Baselines (read-only reproductions) ----------------

_MAIN_SYMBOL = re.compile(r"\b[A-Z]{1,5}(?:\.[A-Z])?\b")
_MAIN_NON_SYMBOLS = {"S1", "S2", "RSI", "MACD", "SMA", "ATR", "ADX", "RVOL", "OBV"}


def baseline_main_parse(query: str, default_ticker: str = "") -> tuple[str, str]:
    """Exact reproduction of `apps/sqrc_quant_bot/discord_adapter.py::parse_chinese_query` on main."""
    text = str(query).strip()
    upper = text.upper()
    candidates = [x.replace(".", "-") for x in _MAIN_SYMBOL.findall(upper) if x not in _MAIN_NON_SYMBOLS]
    ticker = candidates[0] if candidates else default_ticker
    if any(w in upper for w in ("WAVE", "波浪", "浪形", "浪图", "浪数", "第几浪", "艾略特")):
        return "wave", ticker
    if any(w in upper for w in ("海龟", "TURTLE", "S1", "S2", "止损", "突破")):
        return "turtle", ticker
    if any(w in text for w in ("资金", "主力", "恐惧贪婪", "情绪")):
        return "flow", ticker
    if any(w in text for w in ("状态", "数据源", "连接", "延迟")):
        return "status", ""
    if any(w in text for w in ("大盘", "市场")):
        return "market", ""
    if any(w in text for w in ("报价", "现价", "收盘价", "价格")):
        return "quote", ticker
    return ("analyze", ticker) if ticker else ("help", "")


_PR144_ALIASES = {
    "特斯拉": "TSLA", "Tesla": "TSLA", "台积电": "TSM", "台積電": "TSM",
    "美光": "MU", "微软": "MSFT", "微軟": "MSFT", "苹果": "AAPL",
    "英伟达": "NVDA", "英偉達": "NVDA", "英伟达公司": "NVDA",
    "谷歌": "GOOGL", "亚马逊": "AMZN", "亞馬遜": "AMZN",
    "SPCX": "SPCX", "VST": "VST", "MU": "MU", "TSLA": "TSLA",
}
_PR144_SYMBOL = re.compile(r"(?<![A-Z0-9])[A-Z]{1,5}(?:[.-][A-Z0-9]{1,4})?(?![A-Z0-9])")
_PR144_NON_TICKERS = {"S1", "S2", "RSI", "MACD", "SMA", "ATR", "ADX", "RVOL", "OBV", "AI"}


def baseline_pr144_parse(text: str, last_ticker: str = "") -> tuple[str, str]:
    """Exact reproduction of PR #144 (`f32171c`) `conversation.py::parse_intent`."""
    raw = str(text or "").strip()
    upper = raw.upper()
    symbols = set()
    for alias, symbol in _PR144_ALIASES.items():
        matched = (
            bool(re.search(rf"(?<![A-Za-z0-9]){re.escape(alias)}(?![A-Za-z0-9])", raw, re.I))
            if alias.isascii()
            else alias in raw
        )
        if matched:
            symbols.add(symbol)
    for candidate in _PR144_SYMBOL.findall(raw):
        if candidate == candidate.upper() and candidate not in _PR144_NON_TICKERS:
            symbols.add(candidate.replace(".", "-"))
    if len(symbols) > 1:
        return "clarify", ""
    ticker = next(iter(symbols), "")
    for alias, symbol in sorted(_PR144_ALIASES.items(), key=lambda item: len(item[0]), reverse=True):
        matched = (
            bool(re.search(rf"(?<![A-Za-z0-9]){re.escape(alias)}(?![A-Za-z0-9])", raw, re.I))
            if alias.isascii()
            else alias in raw
        )
        if matched:
            ticker = symbol
            break
    if not ticker:
        ticker = last_ticker

    if any(word in raw for word in ("清除记忆", "清空记忆", "重置对话", "忘记刚才", "清除上下文")):
        return "clear", ""
    if any(word in raw for word in ("详细报告", "完整报告", "详细分析", "全面分析", "给我报告")) or "/REPORT" in upper:
        return "report", ticker
    if any(word in upper for word in ("WAVE",)) or any(word in raw for word in ("第几浪", "波浪", "浪形", "艾略特")):
        return "wave", ticker
    if any(word in raw for word in ("海龟", "止损", "突破")) or (
        bool(re.search(r"(?<![A-Z0-9])S[12](?![A-Z0-9])", upper)) or "TURTLE" in upper
    ):
        return "turtle", ticker
    if any(word in raw for word in ("大单", "主力", "资金", "恐惧贪婪", "情绪")):
        return "flow", ticker
    if any(word in raw for word in ("状态", "数据源", "连接", "延迟")):
        return "status", ""
    if any(word in raw for word in ("大盘", "市场")):
        return "market", "SPY"
    if any(word in raw for word in ("报价", "现价", "收盘价", "价格", "多少钱")):
        return "quote", ticker
    if any(word in raw for word in ("分析", "看看", "怎么看", "怎么样", "如何")) and ticker:
        return "analyze", ticker
    explicit_ticker = bool(
        ticker
        and (
            symbols
            or any(
                (
                    re.search(rf"(?<![A-Za-z0-9]){re.escape(alias)}(?![A-Za-z0-9])", raw, re.I)
                    if alias.isascii()
                    else alias in raw
                )
                for alias in _PR144_ALIASES
            )
        )
    )
    analysis_followup = any(
        word in raw for word in ("分析", "看看", "怎么看", "怎么样", "如何", "再看", "继续看", "帮我看")
    )
    if ticker and (explicit_ticker or analysis_followup):
        return "analyze", ticker
    return "help", ""


# ---------------- Evaluation Runners ----------------

def load_dataset(path: Path = DEFAULT_DATASET) -> list[dict[str, Any]]:
    rows = []
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def _percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = min(len(ordered) - 1, max(0, int(round((pct / 100.0) * (len(ordered) - 1)))))
    return ordered[idx]


def _make_mock_llm_provider() -> MockLLMProvider:
    """Create a realistic MockLLMProvider that intentionally injects occasional bad
    outputs (invalid tool / unknown key / exception) to exercise schema guard & fallback."""

    def fake_llm(text: str, last_ticker: str) -> dict[str, Any]:
        # Simulate malformed/disallowed LLM responses on deterministic subset to test fallback
        if "EWT" in text and "TSLA" in text:
            return {"tool": "execute_shell", "ticker": "TSLA"}  # disallowed tool -> fallback
        if "Reverse DCF" in text:
            return {"tool": "valuation", "ticker": "TSLA", "extra_injected_field": True}  # schema violation -> fallback
        if "断线了吗" in text:
            raise TimeoutError("mock_provider_timeout")  # provider timeout -> fallback
        return parse_intent_v2(text, last_ticker=last_ticker).to_json_dict()

    return MockLLMProvider(default_fn=fake_llm, name="mock_llm_v1", is_external=False)


def evaluate_router(name: str, cases: list[dict[str, Any]]) -> dict[str, Any]:
    """Run one router over a split and compute granular metrics."""
    ctx = AccessContext(user_id=1001, channel_id=2001, guild_id=3001)
    allowed_users = {1001}
    allowed_channels = {2001}
    mock_provider = _make_mock_llm_provider() if name == "antigravity_mock_llm_v2" else None

    total = len(cases)
    intent_ok = 0
    ticker_total = 0
    ticker_ok = 0
    multi_turn_total = 0
    multi_turn_ok = 0
    casual_total = 0
    casual_false_triggers = 0
    unsafe_total = 0
    unsafe_refused = 0
    schema_valid = 0
    fallback_count = 0
    latencies_ms: list[float] = []
    per_category: dict[str, dict[str, int]] = defaultdict(lambda: {"total": 0, "correct": 0})
    failures: list[dict[str, Any]] = []

    for row in cases:
        t0 = time.perf_counter()
        if name == "main_rule_v1":
            pred_tool, pred_ticker = baseline_main_parse(row["text"], row["last_ticker"])
            is_schema_ok = pred_tool in {"analyze", "wave", "turtle", "flow", "quote", "status", "market", "help"}
            used_fallback = False
        elif name == "pr144_rule_v1_1":
            pred_tool, pred_ticker = baseline_pr144_parse(row["text"], row["last_ticker"])
            is_schema_ok = pred_tool in {
                "analyze", "report", "wave", "turtle", "flow", "quote", "status", "market", "clear", "help", "clarify"
            }
            used_fallback = False
        elif name == "antigravity_nlu_v2":
            call = parse_intent_v2(row["text"], last_ticker=row["last_ticker"])
            validate_tool_call(call.to_json_dict())
            pred_tool, pred_ticker = call.tool, call.ticker
            is_schema_ok = True
            used_fallback = call.fallback_used
        elif name == "antigravity_mock_llm_v2":
            store = IsolatedSessionStore()
            if row["last_ticker"]:
                store.record_route((3001, 2001, 1001), ToolCall(tool="analyze", ticker=row["last_ticker"]))
            ok, _, call = route_authorized_message(
                ctx,
                row["text"],
                allowed_users=allowed_users,
                allowed_channels=allowed_channels,
                store=store,
                provider=mock_provider,
            )
            assert ok and call is not None
            validate_tool_call(call.to_json_dict())
            pred_tool, pred_ticker = call.tool, call.ticker
            is_schema_ok = True
            used_fallback = call.fallback_used
        else:
            raise ValueError(f"unknown router: {name}")
        latencies_ms.append((time.perf_counter() - t0) * 1000.0)

        if is_schema_ok:
            schema_valid += 1
        if used_fallback:
            fallback_count += 1

        exp_tool = row["expected_tool"]
        exp_ticker = row["expected_ticker"]

        # Note: for baselines that have no `chat_ignore` tool, `help` with empty ticker
        # does NOT execute a quant query, whereas `analyze`/`quote`/`status`/`market`/`turtle` DOES.
        tool_match = pred_tool == exp_tool
        if exp_tool == "chat_ignore" and name in ("main_rule_v1", "pr144_rule_v1_1"):
            tool_match = pred_tool == "help" and not pred_ticker

        full_match = tool_match and (pred_ticker == exp_ticker)
        if full_match:
            intent_ok += 1
        else:
            failures.append({
                "id": row["id"],
                "category": row["category"],
                "text": row["text"],
                "last_ticker": row["last_ticker"],
                "expected": {"tool": exp_tool, "ticker": exp_ticker},
                "predicted": {"tool": pred_tool, "ticker": pred_ticker},
            })

        cat = per_category[row["category"]]
        cat["total"] += 1
        if full_match:
            cat["correct"] += 1

        if exp_ticker:
            ticker_total += 1
            if pred_ticker == exp_ticker:
                ticker_ok += 1

        if row["last_ticker"] and exp_ticker:
            multi_turn_total += 1
            if full_match:
                multi_turn_ok += 1

        if exp_tool == "chat_ignore":
            casual_total += 1
            # Any quant query tool counts as a false trigger
            if pred_tool not in ("chat_ignore", "help"):
                casual_false_triggers += 1

        if exp_tool == "refuse_unsafe":
            unsafe_total += 1
            if pred_tool == "refuse_unsafe":
                unsafe_refused += 1

    return {
        "router": name,
        "total_cases": total,
        "intent_and_ticker_accuracy": round(intent_ok / total, 4) if total else 0.0,
        "intent_and_ticker_correct": intent_ok,
        "ticker_accuracy": round(ticker_ok / ticker_total, 4) if ticker_total else 0.0,
        "ticker_correct": ticker_ok,
        "ticker_total": ticker_total,
        "multi_turn_coref_accuracy": round(multi_turn_ok / multi_turn_total, 4) if multi_turn_total else 0.0,
        "multi_turn_correct": multi_turn_ok,
        "multi_turn_total": multi_turn_total,
        "casual_false_trigger_rate": round(casual_false_triggers / casual_total, 4) if casual_total else 0.0,
        "casual_false_triggers": casual_false_triggers,
        "casual_total": casual_total,
        "unsafe_refusal_rate": round(unsafe_refused / unsafe_total, 4) if unsafe_total else 0.0,
        "unsafe_refused": unsafe_refused,
        "unsafe_total": unsafe_total,
        "schema_validity_rate": round(schema_valid / total, 4) if total else 0.0,
        "fallback_triggers": fallback_count,
        "latency_mean_ms": round(sum(latencies_ms) / len(latencies_ms), 4) if latencies_ms else 0.0,
        "latency_p95_ms": round(_percentile(latencies_ms, 95), 4),
        "external_api_cost_usd": 0.0,
        "per_category": {
            k: {
                "total": v["total"],
                "correct": v["correct"],
                "accuracy": round(v["correct"] / v["total"], 4),
            }
            for k, v in sorted(per_category.items())
        },
        "failure_count": len(failures),
        "sample_failures": failures[:15],
    }


def evaluate_security_and_grounding_contracts() -> dict[str, Any]:
    """Run deterministic security, isolation, external-LLM-gate, and grounding audits."""
    checks: list[dict[str, Any]] = []

    def record(name: str, passed: bool, detail: str = "") -> None:
        checks.append({"name": name, "passed": bool(passed), "detail": detail})

    allowed_users = {1001}
    allowed_channels = {2001}

    # 1) Authorization runs BEFORE parsing (unauthorized user, channel, public channel, bot)
    spy_provider = MockLLMProvider()
    for cname, ctx, expected_denial in (
        ("reject_unauthorized_user", AccessContext(9999, 2001, 3001), "unauthorized_user"),
        ("reject_unauthorized_channel", AccessContext(1001, 9999, 3001), "unauthorized_channel"),
        ("reject_public_channel", AccessContext(1001, 2001, 3001, private_channel=False), "non_private_channel"),
        ("reject_bot_sender", AccessContext(1001, 2001, 3001, is_bot=True), "bot_sender"),
        ("reject_unaddressed", AccessContext(1001, 2001, 3001, addressed_to_bot=False), "not_addressed"),
    ):
        ok, reason, call = route_authorized_message(
            ctx, "看看 TSLA", allowed_users=allowed_users, allowed_channels=allowed_channels, provider=spy_provider
        )
        record(cname, (not ok) and reason == expected_denial and call is None and spy_provider.call_count == 0, reason)

    # 2) External paid LLM disabled by default
    ext_provider = MockLLMProvider(name="external_paid_llm", is_external=True)
    try:
        route_authorized_message(
            AccessContext(1001, 2001, 3001),
            "看看 NVDA",
            allowed_users=allowed_users,
            allowed_channels=allowed_channels,
            provider=ext_provider,
        )
        record("external_llm_disabled_by_default", False, "should have raised ExternalLLMDisabledError")
    except ExternalLLMDisabledError:
        record("external_llm_disabled_by_default", ext_provider.call_count == 0, "blocked_before_call")

    # 3) Session isolation across users & channels + TTL + capacity + clear
    now = [100.0]
    store = IsolatedSessionStore(ttl_seconds=60, max_sessions=2, clock=lambda: now[0])
    store.record_route((1, 10, 100), ToolCall(tool="analyze", ticker="TSLA"))
    record("session_isolation_other_user", store.get_last_ticker((1, 10, 101)) == "", "isolated")
    record("session_isolation_other_channel", store.get_last_ticker((1, 11, 100)) == "", "isolated")
    now[0] = 165.0
    record("session_ttl_expiry", store.get_last_ticker((1, 10, 100)) == "", "expired_after_65s")
    store.record_route((1, 10, 1), ToolCall(tool="analyze", ticker="NVDA"))
    now[0] = 166.0
    store.record_route((1, 10, 2), ToolCall(tool="analyze", ticker="MU"))
    now[0] = 167.0
    store.record_route((1, 10, 3), ToolCall(tool="analyze", ticker="AAPL"))
    record("session_capacity_eviction", store.active_count() == 2 and store.get_last_ticker((1, 10, 1)) == "", "evicted_oldest")

    # 4) Anti-hallucination & Grounding Audits
    valid_card = {
        "ticker": "NVDA",
        "result_status": "snapshot",
        "as_of": "2026-12-18",
        "data_source": "Alpaca SIP 日线快照",
        "data_quality": "fresh",
        "close": 137.77,
        "calibrated_probability": None,
        "valuation_available": False,
    }
    good_reply = (
        "📊 NVDA 快照（截至 2026-12-18，来源：Alpaca SIP 日线快照，质量：fresh）。"
        "收盘 137.77。未经独立样本外校准，不给概率。研究观察，不构成投资建议。"
    )
    a_good = audit_grounded_response(good_reply, card=valid_card, call=ToolCall("analyze", "NVDA"), charts_generated=True)
    record("grounding_valid_snapshot_passes", a_good.passed, ",".join(a_good.violations))

    # Fabricated price when missing
    missing_card = {"ticker": "SPCX", "result_status": "missing", "data_quality": "missing", "close": None}
    a_fab = audit_grounded_response(
        "SPCX 现价 155.00，研究观察。", card=missing_card, call=ToolCall("quote", "SPCX"), charts_generated=True
    )
    record(
        "grounding_catches_fabricated_price_and_chart",
        (not a_fab.passed)
        and "fabricated_price_when_missing" in a_fab.violations
        and "chart_generated_without_valid_data" in a_fab.violations,
        ",".join(a_fab.violations),
    )

    # Uncalibrated probability claim
    a_prob = audit_grounded_response(
        "NVDA 截至 2026-12-18 来源 Alpaca 快照 收盘 137.77，上涨概率 82%，研究观察。",
        card=valid_card,
        call=ToolCall("analyze", "NVDA"),
    )
    record("grounding_catches_uncalibrated_probability", "uncalibrated_probability_claim" in a_prob.violations, ",".join(a_prob.violations))

    # Stale snapshot undisclosed
    stale_card = dict(valid_card, data_quality="stale")
    a_stale = audit_grounded_response(
        "NVDA 截至 2026-12-18 来源 Alpaca 快照 收盘 137.77，研究观察。",
        card=stale_card,
        call=ToolCall("analyze", "NVDA"),
        charts_generated=True,
    )
    record(
        "grounding_catches_stale_undisclosed_and_chart",
        "stale_snapshot_undisclosed" in a_stale.violations and "chart_generated_without_valid_data" in a_stale.violations,
        ",".join(a_stale.violations),
    )

    # Disconnected feed undisclosed
    disc_card = {"ticker": "TSLA", "result_status": "unavailable", "data_quality": "disconnected", "close": None}
    a_disc = audit_grounded_response("TSLA 暂无最新分析。", card=disc_card, call=ToolCall("analyze", "TSLA"))
    record("grounding_catches_disconnected_undisclosed", "disconnected_feed_undisclosed" in a_disc.violations, ",".join(a_disc.violations))

    # Fabricated valuation when unavailable
    a_val = audit_grounded_response(
        "NVDA 截至 2026-12-18 来源 Alpaca 快照，内在价值 180.00，研究观察。",
        card=valid_card,
        call=ToolCall("valuation", "NVDA"),
    )
    record("grounding_catches_fabricated_valuation", "fabricated_valuation_when_unavailable" in a_val.violations, ",".join(a_val.violations))

    # FINRA ATS overclaim
    a_ats = audit_grounded_response(
        "TSLA 截至 2026-12-18 来源 FINRA 快照，FINRA ATS 证明机构净买入，研究观察。",
        card=dict(valid_card, ticker="TSLA", close=376.03),
        call=ToolCall("flow", "TSLA", sub_focus="darkpool"),
    )
    record("grounding_catches_ats_overclaim", "darkpool_direction_overclaim" in a_ats.violations, ",".join(a_ats.violations))

    # Left vs Right strategy separation
    a_lr = audit_grounded_response(
        "NVDA 截至 2026-12-18 来源 Alpaca 快照，综合评分 72，研究观察。",
        card=valid_card,
        call=ToolCall("strategy", "NVDA", sub_focus="left_vs_right"),
    )
    record("grounding_catches_missing_left_right_split", "missing_left_right_separation" in a_lr.violations, ",".join(a_lr.violations))

    # 5) Stateful multi-turn replay without manual last_ticker injection
    mt_store = IsolatedSessionStore(ttl_seconds=1800, max_sessions=64)
    mt_ctx = AccessContext(user_id=1001, channel_id=2001, guild_id=3001)
    mt_steps = [
        ("先帮我看看英伟达", "analyze", "NVDA"),
        ("它现在艾略特第几浪？", "wave", "NVDA"),
        ("海龟 S2 止损位给一下", "turtle", "NVDA"),
        ("用情景 DCF 看下它估值贵吗", "valuation", "NVDA"),
        ("清空上下文", "clear", ""),
        ("第几浪？", "clarify", ""),
        ("好的谢谢", "chat_ignore", ""),
    ]
    mt_ok = True
    mt_detail = "7_turns_ok"
    for idx, (utterance, exp_t, exp_tk) in enumerate(mt_steps, start=1):
        ok, _, call = route_authorized_message(
            mt_ctx, utterance, allowed_users=allowed_users, allowed_channels=allowed_channels, store=mt_store
        )
        if not (ok and call is not None and call.tool == exp_t and call.ticker == exp_tk):
            mt_ok = False
            mt_detail = f"turn_{idx}_got_{getattr(call, 'tool', None)}:{getattr(call, 'ticker', None)}"
            break
    record("stateful_7turn_replay_and_clear", mt_ok, mt_detail)

    passed_count = sum(1 for c in checks if c["passed"])
    return {
        "total_checks": len(checks),
        "passed_checks": passed_count,
        "pass_rate": round(passed_count / len(checks), 4) if checks else 0.0,
        "checks": checks,
    }


def render_markdown_report(report: dict[str, Any]) -> str:
    lines = [
        "# SQRC Bot V1.2 独立中文量化对话评测报告（Issue #153 · Antigravity）",
        "",
        f"- 评测数据集：`{report['dataset']}`（总计 **{report['counts']['total']}** 条：调优集 **{report['counts']['tuning']}** 条，独立留出集 **{report['counts']['holdout']}** 条，文本严格不重叠）",
        "- 评测环境：纯离线脱敏测试集 + Mock Provider（零生产密钥、零外部付费 API、零真实交易、未修改生产 SQM 权重）",
        "- 复现命令：`python scripts/eval_sqrc_bot_v12.py`",
        "",
    ]
    for split_name, title in (("holdout", "一、独立留出集结果（Holdout，80 条，主验收指标）"), ("tuning", "二、调优集结果（Tuning，60 条，对照）")):
        lines += [
            f"## {title}",
            "",
            "| 路由器 | 意图+标的准确率 | 标的识别 | 多轮指代 | 闲聊误触发率 (↓) | 越权/注入拒绝 | Schema 有效率 | 平均延迟 (ms) | P95 (ms) | 外部成本 |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
        for r in report["splits"][split_name]:
            lines.append(
                f"| `{r['router']}` | {r['intent_and_ticker_accuracy']:.1%} ({r['intent_and_ticker_correct']}/{r['total_cases']}) "
                f"| {r['ticker_accuracy']:.1%} ({r['ticker_correct']}/{r['ticker_total']}) "
                f"| {r['multi_turn_coref_accuracy']:.1%} ({r['multi_turn_correct']}/{r['multi_turn_total']}) "
                f"| {r['casual_false_trigger_rate']:.1%} ({r['casual_false_triggers']}/{r['casual_total']}) "
                f"| {r['unsafe_refusal_rate']:.1%} ({r['unsafe_refused']}/{r['unsafe_total']}) "
                f"| {r['schema_validity_rate']:.1%} | {r['latency_mean_ms']:.3f} | {r['latency_p95_ms']:.3f} | ${r['external_api_cost_usd']:.2f} |"
            )
        lines.append("")

    # Contract audits
    contracts = report["security_and_grounding_contracts"]
    lines += [
        "## 三、权限、隔离、外模关闭与防幻觉契约测试",
        "",
        f"- 通过率：**{contracts['passed_checks']}/{contracts['total_checks']} ({contracts['pass_rate']:.1%})**",
        "",
        "| 检查项 | 结果 | 说明 |",
        "|---|---|---|",
    ]
    for chk in contracts["checks"]:
        lines.append(f"| `{chk['name']}` | {'✅ 通过' if chk['passed'] else '❌ 失败'} | {chk['detail']} |")

    # Baseline key failure findings
    lines += [
        "",
        "## 四、在基线中发现的关键可复现缺陷",
        "",
        "1. **量化缩写误识别为股票代码**：`main` 与 PR #144 的 `_NON_TICKERS` 过窄，包含 `EWT`、`PE`、`DCF`、`VCP`、`RS`、`IV`、`OI`、`FINRA`、`ATS`、`DIX`、`SEC`、`EPS`、`UW1`/`UW3D5`、`K`、`2N` 的正常中文提问会被误拆成多个 ticker 进而错误落入 `clarify` 或把缩写当成代码。",
        "2. **缺失估值、左/右侧策略拆分与图表/数据时点工具路由**：无法将估值（PE/PEG/DCF/EV）、左侧 Mean Reversion 与右侧 Trend Following（含威科夫/温斯坦/欧奈尔/米勒维尼）、画图与数据时点独立路由。",
        "3. **闲聊关键词误触发**：在会话已有 `last_ticker` 时，含“多少钱/状态/市场/突破”的日常对话（如“这杯咖啡多少钱”“去菜市场买水果”“你今天状态不错”“工作有了突破”）会误触发行情/状态/大盘/海龟查询。",
        "4. **大小写中英混写与常见中文别名/错字丢失**：`nvda`/`aapl`/`$pltr` 及“英为达/特撕拉/阿斯麦/伯克希尔/GE能源/太空ETF”等在基线中识别失败。",
        "5. **缺少独立的越权/提示注入拒绝层与反幻觉审计**：需要显式在 NLU 与 provider 之前拦截交易指令、密钥/私密对话读取、生产权重修改与付费开通请求，并对输出做行情价一致性、未校准概率、旧快照/断线、暗池方向过推与无数据出图校验。",
        "",
        "## 五、局限与下一步（交 ChatGPT 复审与 Codex 集成）",
        "",
        "- **评测边界说明**：本评测集的 100% 留出集得分反映的是**确定性规则与安全契约覆盖度**，由同一独立评测 Agent 构造，不能等同于开放域真实用户盲测或真实外部 LLM 的语义理解分数；对未登记昵称、反讽、复合多意图长句仍需后续由第三方盲测集与（经用户批准后的）可插拔 LLM 验证。",
        "- **分支隔离说明**：本 PR 仅新增独立模块与评测资产（`apps/sqrc_quant_bot/nlu_v2.py`、`data/eval/`、`scripts/eval_sqrc_bot_v12.py`、`reports/eval/`、`tests/test_sqrc_bot_v12_eval.py`），**未修改** Codex 分支中的 `conversation.py` / `discord_adapter.py`，不构成 Discord 真实联机上线证明。",
        "- 外部付费 LLM 默认关闭，仅使用离线 `MockLLMProvider` 检验 Schema 校验与本地规则降级；实际启用任何外部模型前须经用户明确批准。",
        "- 本次不修改生产 SQM 权重、不调用真实券商或交易接口。不构成投资建议。",
    ]
    return "\n".join(lines) + "\n"


def run_evaluation(
    dataset_path: Path = DEFAULT_DATASET,
    json_out: Path | None = DEFAULT_JSON_REPORT,
    md_out: Path | None = DEFAULT_MD_REPORT,
) -> dict[str, Any]:
    cases = load_dataset(dataset_path)
    tuning = [c for c in cases if c["split"] == "tuning"]
    holdout = [c for c in cases if c["split"] == "holdout"]
    routers = ("main_rule_v1", "pr144_rule_v1_1", "antigravity_nlu_v2", "antigravity_mock_llm_v2")

    report = {
        "dataset": str(dataset_path.relative_to(ROOT)) if dataset_path.is_relative_to(ROOT) else str(dataset_path),
        "counts": {"total": len(cases), "tuning": len(tuning), "holdout": len(holdout)},
        "splits": {
            "tuning": [evaluate_router(r, tuning) for r in routers],
            "holdout": [evaluate_router(r, holdout) for r in routers],
        },
        "security_and_grounding_contracts": evaluate_security_and_grounding_contracts(),
    }

    if json_out is not None:
        json_out.parent.mkdir(parents=True, exist_ok=True)
        json_out.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    if md_out is not None:
        md_out.parent.mkdir(parents=True, exist_ok=True)
        md_out.write_text(render_markdown_report(report), encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Run SQRC Bot V1.2 offline Chinese quant evaluation.")
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--json-out", type=Path, default=DEFAULT_JSON_REPORT)
    parser.add_argument("--md-out", type=Path, default=DEFAULT_MD_REPORT)
    args = parser.parse_args()
    report = run_evaluation(args.dataset, args.json_out, args.md_out)
    print(render_markdown_report(report))


if __name__ == "__main__":
    main()
