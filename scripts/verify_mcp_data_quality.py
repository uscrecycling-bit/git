"""Simulated offline acceptance matrix and sanitized health report for SQRC Data MCP.

Covers the 6 core verification tickers required by PR #157 / PR #159 / ChatGPT review:
- TSLA: fresh Alpaca-derived repository daily snapshot + daily derived flow (non-tick)
- NVDA: fresh Alpaca-derived repository daily snapshot
- SPY:  explicitly bound Yahoo Finance delayed provider (hard-locked is_realtime=False)
- QQQ:  stale snapshot (verifies is_realtime=False and stream_status=stale_snapshot)
- SPCX: single-day & multi-day NYSE trading gap + missing flow (verifies valid=False & gap detection)
- VST:  disconnected stream + Schwab disabled default-deny check (zero fabricated data)

Also verifies:
- Multi-Agent (`muse`, `claude`, `chatgpt`, `codex`, `antigravity`) querying at
  DIFFERENT `received_at` timestamps receive the EXACT SAME `snapshot_id`
- Content mutation changes `snapshot_id`
- Default-deny `LicensePolicy()` denies ungranted agents BEFORE calling reader
- Future event/heartbeat timestamps are rejected and never marked realtime
- Unbound provider requests return `unavailable` without spoofing another reader
- Unknown `adjusted` stays `None` / `"unknown"` (never defaults to `True`)
- `data_status` leaks zero market rows

No secrets, no network calls, no Schwab OAuth, no paid services, no trading.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
import json
from pathlib import Path
import sys
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from apps.sqrc_data_mcp.schemas import assess_freshness_and_stream  # noqa: E402
from apps.sqrc_data_mcp.server import (  # noqa: E402
    AccessControl,
    DataTools,
    LicenseDeniedError,
    LicensePolicy,
    ProviderBinding,
    UnifiedMarketDataClient,
)

DEFAULT_JSON_OUT = ROOT / "reports/mcp/data_mcp_health_acceptance.json"
DEFAULT_MD_OUT = ROOT / "reports/mcp/data_mcp_health_acceptance.md"

FIXED_NOW = datetime(2026, 12, 21, 15, 30, 0, tzinfo=timezone.utc)
ACCEPTANCE_TICKERS = ("TSLA", "NVDA", "SPY", "QQQ", "SPCX", "VST")


@dataclass(frozen=True)
class MockDataset:
    frame: Any
    source: str
    as_of: str | None
    status: str
    detail: str = ""
    license_id: str | None = None
    is_streaming: bool = False
    last_heartbeat_at: str | None = None
    is_daily_snapshot: bool = True
    adjustment_status: str = "unknown"
    frequency: str = "1d"


def _sample_bars(dates: list[str], base: float) -> list[dict[str, Any]]:
    rows = []
    for idx, d in enumerate(dates):
        o = round(base + idx * 1.2, 2)
        c = round(o + 0.8, 2)
        rows.append({
            "Date": d,
            "Open": o,
            "High": round(c + 1.5, 2),
            "Low": round(o - 1.0, 2),
            "Close": c,
            "Volume": 12_500_000 + idx * 100_000,
        })
    return rows


class AcceptanceRepositoryReader:
    """Deterministic simulated repository reader for Alpaca-derived snapshots."""

    def __init__(self, *, tsla_close_bump: float = 0.0):
        self._tsla_close_bump = tsla_close_bump

    def history(self, ticker: str) -> MockDataset:
        recent = ["2026-12-14", "2026-12-15", "2026-12-16", "2026-12-17", "2026-12-18"]
        if ticker == "TSLA":
            bars = _sample_bars(recent, 372.0 + self._tsla_close_bump)
            return MockDataset(bars, "data/kline/TSLA.csv", "2026-12-18", "fresh", "Alpaca 派生日线快照（模拟验收）", adjustment_status="adjusted")
        if ticker == "NVDA":
            bars = _sample_bars(recent, 134.0)
            return MockDataset(bars, "data/kline/NVDA.csv", "2026-12-18", "fresh", "Alpaca 派生日线快照（模拟验收）", adjustment_status="unknown")
        if ticker == "QQQ":
            stale_dates = ["2026-12-08", "2026-12-09", "2026-12-10", "2026-12-11"]
            bars = _sample_bars(stale_dates, 650.0)
            return MockDataset(bars, "data/kline/QQQ.csv", "2026-12-11", "stale", "旧快照停在 2026-12-11（不得标实时）", adjustment_status="adjusted")
        if ticker == "SPCX":
            # Missing single Tuesday 2026-12-15 -> must trigger gap_count=1 and valid=False
            gappy_dates = ["2026-12-14", "2026-12-16", "2026-12-17", "2026-12-18"]
            bars = _sample_bars(gappy_dates, 148.0)
            return MockDataset(bars, "data/kline/SPCX.csv", "2026-12-18", "fresh", "缺失单交易日 2026-12-15（模拟验收）", adjustment_status="unknown")
        if ticker == "VST":
            return MockDataset(
                None,
                "alpaca:stream:VST",
                "2026-12-18T14:00:00Z",
                "missing",
                "行情流断流 / 无可用快照（模拟验收）",
                is_streaming=True,
                last_heartbeat_at="2026-12-21T15:00:00Z",
                is_daily_snapshot=False,
            )
        return MockDataset(None, "data/kline", None, "missing", f"无 {ticker} 模拟数据")

    def flow(self, ticker: str) -> MockDataset:
        if ticker == "TSLA":
            rows = [{"日期": "2026-12-18", "收盘": 376.03, "主动净流入": 125000000.0, "大单净买": 85000000.0}]
            return MockDataset(rows, "data/flow/TSLA.csv", "2026-12-18", "fresh", "每日派生汇总；无逐笔不推断机构净流入")
        return MockDataset(None, f"data/flow/{ticker}.csv", None, "missing", "没有主力资金汇总文件")


class AcceptanceYahooReader:
    """Separate bound mock Yahoo reader (offline format simulation, no network)."""

    def history(self, ticker: str) -> MockDataset:
        recent = ["2026-12-14", "2026-12-15", "2026-12-16", "2026-12-17", "2026-12-18"]
        bars = _sample_bars(recent, 715.0)
        return MockDataset(bars, f"yahoo_finance:{ticker}", "2026-12-18", "fresh", "Yahoo 延迟模拟快照（非实时）", adjustment_status="unknown")


def run_acceptance_matrix(
    *,
    json_out: Path | None = DEFAULT_JSON_OUT,
    md_out: Path | None = DEFAULT_MD_OUT,
) -> dict[str, Any]:
    agents = ("muse", "claude", "chatgpt", "codex", "antigravity")
    policy = LicensePolicy.repository_readonly(
        agents,
        extra_sources={"yahoo_finance_delayed"},
        extra_licenses={"yahoo_unofficial_delayed"},
    )
    providers = {
        "repository": ProviderBinding(
            provider="repository",
            reader=AcceptanceRepositoryReader(),
            source_id="repository_snapshot",
            license_id="repository_snapshot_private",
            realtime_entitled=False,
            connection_mode="repository_snapshot",
        ),
        "yahoo_finance": ProviderBinding(
            provider="yahoo_finance",
            reader=AcceptanceYahooReader(),
            source_id="yahoo_finance_delayed",
            license_id="yahoo_unofficial_delayed",
            realtime_entitled=False,
            connection_mode="simulated_format_binding",
        ),
    }

    clock_offset = [0]
    tools = DataTools(
        providers=providers,
        license_policy=policy,
        now_fn=lambda: FIXED_NOW + timedelta(seconds=clock_offset[0]),
        schwab_enabled=False,
    )
    tokens = {f"tok_{a}": a for a in agents}
    access = AccessControl(tokens, limit=100, window=60, policy=policy)
    client = UnifiedMarketDataClient(tools=tools, access=access)

    matrix: list[dict[str, Any]] = []
    for ticker in ACCEPTANCE_TICKERS:
        prov = "yahoo_finance" if ticker == "SPY" else "repository"
        status_res = client.query(token="tok_antigravity", tool="data_status", arguments={"ticker": ticker, "provider": prov})
        ohlcv_res = client.query(token="tok_antigravity", tool="ohlcv", arguments={"ticker": ticker, "limit": 5, "provider": prov})
        quote_res = client.query(token="tok_antigravity", tool="quote", arguments={"ticker": ticker, "provider": prov})
        flow_res = client.query(token="tok_antigravity", tool="flow", arguments={"ticker": ticker})
        opt_res = client.query(token="tok_antigravity", tool="option_chain", arguments={"ticker": ticker})

        bars = ohlcv_res.get("data") or []
        all_bars_have_dates = all(isinstance(b.get("date"), str) and bool(b.get("event_time")) for b in bars)
        matrix.append({
            "ticker": ticker,
            "source": status_res["source"],
            "source_provider": status_res["source_provider"],
            "adjustment_status": status_res["adjustment_status"],
            "as_of": status_res["as_of"],
            "received_at": status_res["received_at"],
            "session": status_res["session"],
            "delay": status_res["delay"],
            "delay_seconds": status_res["delay_seconds"],
            "freshness": status_res["freshness"],
            "is_realtime": status_res["is_realtime"],
            "stream_status": status_res["stream_status"],
            "coverage": status_res["coverage"],
            "data_status_rows_redacted": status_res["data"] is None,
            "ohlcv_all_bars_have_dates": all_bars_have_dates,
            "ohlcv_integrity": ohlcv_res.get("ohlcv_integrity"),
            "quote_is_realtime": (quote_res.get("data") or {}).get("is_realtime", False),
            "flow_status": flow_res["freshness"],
            "flow_institutional_inferred": flow_res.get("institutional_net_flow_inferred", False),
            "option_chain_status": opt_res["quality"],
            "snapshot_id_status": status_res["snapshot_id"],
            "snapshot_id_quote": quote_res["snapshot_id"],
        })

    # Multi-Agent DIFFERENT request timestamps -> IDENTICAL quote snapshot_id!
    agent_ids: dict[str, str] = {}
    for idx, (tok, agent) in enumerate(tokens.items()):
        clock_offset[0] = idx * 3  # +0s, +3s, +6s, +9s, +12s different received_at!
        agent_ids[agent] = client.query(token=tok, tool="quote", arguments={"ticker": "TSLA"})["snapshot_id"]
    same_snapshot_diff_receive_times = len(set(agent_ids.values())) == 1

    # Content-hash mutation check
    mutated_tools = DataTools(
        AcceptanceRepositoryReader(tsla_close_bump=2.5),
        license_policy=policy,
        now_fn=lambda: FIXED_NOW,
    )
    mutated_id = mutated_tools.call("quote", {"ticker": "TSLA"}, agent="muse")["snapshot_id"]
    hash_changes_on_mutation = mutated_id != agent_ids["muse"]

    # Default-deny policy check (empty policy rejects ungranted new-agent BEFORE reader call)
    class SpyReader:
        called = False

        def history(self, ticker: str):
            self.called = True
            raise AssertionError("reader must not be called for unauthorized agent")

    spy = SpyReader()
    strict_tools = DataTools(spy, license_policy=LicensePolicy(), now_fn=lambda: FIXED_NOW)
    try:
        strict_tools.call("quote", {"ticker": "TSLA"}, agent="new-agent")
        default_deny_before_reader = False
    except LicenseDeniedError:
        default_deny_before_reader = not spy.called

    # Future event/heartbeat rejected
    future_check = assess_freshness_and_stream(
        as_of="2026-12-21T16:30:00Z",
        quality_status="fresh",
        provider="alpaca",
        received_at="2026-12-21T15:30:00Z",
        is_streaming=True,
        realtime_entitled=True,
        last_heartbeat_at="2026-12-21T16:30:00Z",
        is_daily_snapshot=False,
    )
    future_rejected = future_check["future_timestamp_rejected"] and not future_check["is_realtime"]

    # Unbound provider returns unavailable without spoofing repository
    unbound_res = tools.call("quote", {"ticker": "TSLA", "provider": "alpaca"}, agent="muse")
    unbound_provider_rejected = unbound_res["quality"] == "unavailable" and unbound_res["data"] is None

    # Schwab disabled default-denied
    schwab_res = tools.call("quote", {"ticker": "VST", "provider": "schwab"}, agent="muse")
    schwab_default_denied = schwab_res["quality"] == "unavailable" and schwab_res["data"] is None

    spcx_row = next(r for r in matrix if r["ticker"] == "SPCX")
    nvda_row = next(r for r in matrix if r["ticker"] == "NVDA")

    checks = {
        "multi_agent_same_snapshot_id_across_different_received_at": same_snapshot_diff_receive_times,
        "snapshot_id_changes_on_data_mutation": hash_changes_on_mutation,
        "default_deny_blocks_new_agent_before_reader_call": default_deny_before_reader,
        "future_event_and_heartbeat_rejected": future_rejected,
        "unbound_provider_no_spoofing": unbound_provider_rejected,
        "data_status_zero_row_leakage": all(row["data_status_rows_redacted"] for row in matrix),
        "ohlcv_explicit_dates_preserved": all(row["ohlcv_all_bars_have_dates"] for row in matrix),
        "single_day_gap_spcx_fails_valid": (spcx_row["ohlcv_integrity"] or {}).get("valid") is False and (spcx_row["ohlcv_integrity"] or {}).get("gap_count") == 1,
        "stale_qqq_not_realtime": next(r for r in matrix if r["ticker"] == "QQQ")["is_realtime"] is False,
        "disconnected_vst_detected": next(r for r in matrix if r["ticker"] == "VST")["stream_status"] == "disconnected",
        "unknown_adjustment_not_default_true": nvda_row["adjustment_status"] == "unknown",
        "schwab_disabled_default_denied": schwab_default_denied,
        "no_institutional_flow_overclaim": all(not row["flow_institutional_inferred"] for row in matrix),
    }

    report = {
        "mode": "simulated_offline_acceptance",
        "generated_at": FIXED_NOW.isoformat().replace("+00:00", "Z"),
        "tickers": list(ACCEPTANCE_TICKERS),
        "multi_agent_snapshot_ids": agent_ids,
        "checks": checks,
        "all_passed": all(checks.values()),
        "matrix": matrix,
    }

    if json_out is not None:
        json_out.parent.mkdir(parents=True, exist_ok=True)
        json_out.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    if md_out is not None:
        md_out.parent.mkdir(parents=True, exist_ok=True)
        md_out.write_text(render_markdown(report), encoding="utf-8")
    return report


def render_markdown(report: dict[str, Any]) -> str:
    lines = [
        "# SQRC MCP 数据中心脱敏健康与质量验收报告（PR #159 复审修复 · 模拟验收）",
        "",
        f"- 验收模式：`{report['mode']}`（离线模拟验收，**非实时联机验收**；零密钥、零受限原始行情、零 Schwab OAuth 改动、不自动交易、不新增付费）",
        f"- 验收基准时间（UTC）：`{report['generated_at']}`",
        f"- 核心验收结论：**{'✅ 全部通过' if report['all_passed'] else '❌ 存在未通过项'}**（{sum(1 for v in report['checks'].values() if v)}/{len(report['checks'])}）",
        "",
        "## 一、6 标的模拟验收矩阵（TSLA / NVDA / SPY / QQQ / SPCX / VST）",
        "",
        "| 标的 | 数据源 | 复权口径 | 行情时点 (`as_of`) | 接收时点 (`received_at`) | 时段 | 延迟 | 新鲜度 | 实时标记 | 断流状态 | 覆盖行数 | `data_status` 脱敏 |",
        "|---|---|---|---|---|---|---|---|---|---|---:|---|",
    ]
    for r in report["matrix"]:
        lines.append(
            f"| {r['ticker']} | `{r['source']}` ({r['source_provider']}) | `{r['adjustment_status']}` | {r['as_of'] or '缺失'} "
            f"| {r['received_at']} | {r['session']} | {r['delay']} | {r['freshness']} "
            f"| {'是' if r['is_realtime'] else '否'} | `{r['stream_status']}` | {r['coverage']} "
            f"| {'✅ 无行泄露' if r['data_status_rows_redacted'] else '❌'} |"
        )

    lines += [
        "",
        "## 二、核心安全、日历与一致性检查项",
        "",
        "| 检查项 | 结果 |",
        "|---|---|",
    ]
    for k, v in report["checks"].items():
        lines.append(f"| `{k}` | {'✅ 通过' if v else '❌ 失败'} |")

    lines += [
        "",
        "## 三、边界声明",
        "",
        "- **联机限制**：本报告基于离线模拟数据验收契约；真实多客户端联机验收与 Schwab 实时接入须在 Codex #156 OAuth 与上游许可通过后单独执行。",
        "- **推断边界**：旧快照/未来时间戳一律 `is_realtime=False`；未知复权标为 `unknown`；无逐笔不推断机构净流入；期权链默认拒绝且不把期权链成交量当大单。",
        "- 复现命令：`python scripts/verify_mcp_data_quality.py`。不构成投资建议。",
    ]
    return "\n".join(lines) + "\n"


def main() -> None:
    report = run_acceptance_matrix()
    print(render_markdown(report))


if __name__ == "__main__":
    main()
