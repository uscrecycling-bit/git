"""Simulated offline acceptance matrix and sanitized health report for SQRC Data MCP.

Covers the 6 core verification tickers required by PR #157 / ChatGPT review:
- TSLA: fresh Alpaca-derived repository daily snapshot + daily derived flow (non-tick)
- NVDA: fresh Alpaca-derived repository daily snapshot
- SPY:  Yahoo Finance delayed normalized format
- QQQ:  stale snapshot (verifies is_realtime=False and stream_status=stale_snapshot)
- SPCX: gappy OHLCV history + missing flow (verifies gap detection and explicit missingness)
- VST:  disconnected stream + Schwab disabled default-deny check (zero fabricated data)

Also verifies multi-Agent same-snapshot consistency (muse, claude, chatgpt, codex,
antigravity), content-hash mutation sensitivity, metadata-only `data_status`,
default-deny license enforcement, and option-chain/flow inference boundaries.

No secrets, no network calls, no Schwab OAuth, no paid services, no trading.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
import json
from pathlib import Path
import sys
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from apps.sqrc_data_mcp.server import (  # noqa: E402
    AccessControl,
    AgentGrant,
    DataTools,
    LicenseDeniedError,
    LicensePolicy,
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
    provider: str = "alpaca"
    license_id: str | None = None
    is_streaming: bool = False
    last_heartbeat_at: str | None = None
    is_daily_snapshot: bool = True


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


class AcceptanceMockReader:
    """Deterministic simulated repository reader for the 6-ticker acceptance matrix."""

    def __init__(self, *, tsla_close_bump: float = 0.0):
        self._tsla_close_bump = tsla_close_bump

    def history(self, ticker: str) -> MockDataset:
        recent = ["2026-12-14", "2026-12-15", "2026-12-16", "2026-12-17", "2026-12-18"]
        if ticker == "TSLA":
            bars = _sample_bars(recent, 372.0 + self._tsla_close_bump)
            return MockDataset(bars, "data/kline/TSLA.csv", "2026-12-18", "fresh", "Alpaca 派生日线快照（模拟验收）", provider="alpaca")
        if ticker == "NVDA":
            bars = _sample_bars(recent, 134.0)
            return MockDataset(bars, "data/kline/NVDA.csv", "2026-12-18", "fresh", "Alpaca 派生日线快照（模拟验收）", provider="alpaca")
        if ticker == "SPY":
            bars = _sample_bars(recent, 715.0)
            return MockDataset(
                bars,
                "yahoo_finance:SPY",
                "2026-12-18",
                "fresh",
                "Yahoo Finance 延迟日线快照（模拟验收）",
                provider="yahoo_finance",
                license_id="yahoo_unofficial_delayed",
            )
        if ticker == "QQQ":
            stale_dates = ["2026-12-08", "2026-12-09", "2026-12-10", "2026-12-11"]
            bars = _sample_bars(stale_dates, 650.0)
            return MockDataset(
                bars,
                "data/kline/QQQ.csv",
                "2026-12-11",
                "stale",
                "旧快照停在 2026-12-11（模拟验收：不得标实时）",
                provider="alpaca",
            )
        if ticker == "SPCX":
            # Intentional 3-weekday gap between 2026-12-10 and 2026-12-16
            gappy_dates = ["2026-12-09", "2026-12-10", "2026-12-16", "2026-12-17", "2026-12-18"]
            bars = _sample_bars(gappy_dates, 148.0)
            return MockDataset(
                bars,
                "data/kline/SPCX.csv",
                "2026-12-18",
                "gappy",
                "历史存在交易日缺口（模拟验收）",
                provider="alpaca",
            )
        if ticker == "VST":
            return MockDataset(
                None,
                "alpaca:stream:VST",
                "2026-12-18T14:00:00Z",
                "missing",
                "行情流断流 / 无可用快照（模拟验收）",
                provider="alpaca",
                is_streaming=True,
                last_heartbeat_at="2026-12-21T15:00:00Z",  # 30 minutes stale -> disconnected!
                is_daily_snapshot=False,
            )
        return MockDataset(None, "data/kline", None, "missing", f"无 {ticker} 模拟数据", provider="alpaca")

    def flow(self, ticker: str) -> MockDataset:
        if ticker == "TSLA":
            rows = [{"日期": "2026-12-18", "收盘": 376.03, "主动净流入": 125000000.0, "大单净买": 85000000.0}]
            return MockDataset(rows, "data/flow/TSLA.csv", "2026-12-18", "fresh", "每日派生汇总；无逐笔不推断机构净流入", provider="alpaca")
        return MockDataset(None, f"data/flow/{ticker}.csv", None, "missing", "没有主力资金汇总文件", provider="alpaca")


def run_acceptance_matrix(
    *,
    json_out: Path | None = DEFAULT_JSON_OUT,
    md_out: Path | None = DEFAULT_MD_OUT,
) -> dict[str, Any]:
    reader = AcceptanceMockReader()
    tools = DataTools(reader, now_fn=lambda: FIXED_NOW, schwab_enabled=False)
    tokens = {
        "tok_muse": "muse",
        "tok_claude": "claude",
        "tok_chatgpt": "chatgpt",
        "tok_codex": "codex",
        "tok_antigravity": "antigravity",
    }
    access = AccessControl(tokens, limit=100, window=60)
    client = UnifiedMarketDataClient(tools=tools, access=access)

    matrix: list[dict[str, Any]] = []
    for ticker in ACCEPTANCE_TICKERS:
        status_res = client.query(token="tok_antigravity", tool="data_status", arguments={"ticker": ticker})
        ohlcv_res = client.query(token="tok_antigravity", tool="ohlcv", arguments={"ticker": ticker, "limit": 5})
        quote_res = client.query(token="tok_antigravity", tool="quote", arguments={"ticker": ticker})
        flow_res = client.query(token="tok_antigravity", tool="flow", arguments={"ticker": ticker})
        opt_res = client.query(token="tok_antigravity", tool="option_chain", arguments={"ticker": ticker})

        bars = ohlcv_res.get("data") or []
        all_bars_have_dates = all(isinstance(b.get("date"), str) and bool(b.get("event_time")) for b in bars)
        matrix.append({
            "ticker": ticker,
            "source": status_res["source"],
            "source_provider": status_res["source_provider"],
            "source_verified": status_res["source_verified"],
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
            "option_chain_boundary": opt_res.get("inference_boundary", ""),
            "snapshot_id_status": status_res["snapshot_id"],
            "snapshot_id_ohlcv": ohlcv_res["snapshot_id"],
        })

    # Multi-Agent same-snapshot verification (5 AI agents get identical snapshot_id)
    agent_ids = {
        agent: client.query(token=tok, tool="ohlcv", arguments={"ticker": "TSLA", "limit": 5})["snapshot_id"]
        for tok, agent in tokens.items()
    }
    same_snapshot_all_agents = len(set(agent_ids.values())) == 1

    # Content-hash mutation check: changing TSLA close changes snapshot_id
    mutated_tools = DataTools(AcceptanceMockReader(tsla_close_bump=2.5), now_fn=lambda: FIXED_NOW)
    mutated_id = mutated_tools.call("ohlcv", {"ticker": "TSLA", "limit": 5}, agent="muse")["snapshot_id"]
    hash_changes_on_mutation = mutated_id != agent_ids["muse"]

    # Default-deny Schwab check (no OAuth, no fabricated data)
    schwab_res = tools.call("quote", {"ticker": "VST", "provider": "schwab"}, agent="muse")
    schwab_default_denied = schwab_res["quality"] == "unavailable" and schwab_res["data"] is None and "default_denied" in schwab_res["license_flags"]

    # Default-deny license check for restricted agent
    restricted_policy = LicensePolicy(
        grants={"limited_agent": AgentGrant(allowed_tools=frozenset({"data_status"}), allowed_licenses=frozenset())}
    )
    restricted_tools = DataTools(reader, license_policy=restricted_policy, now_fn=lambda: FIXED_NOW)
    try:
        restricted_tools.call("quote", {"ticker": "TSLA"}, agent="limited_agent")
        license_gate_enforced = False
    except LicenseDeniedError:
        license_gate_enforced = True

    checks = {
        "multi_agent_same_snapshot_id": same_snapshot_all_agents,
        "snapshot_id_changes_on_data_mutation": hash_changes_on_mutation,
        "data_status_zero_row_leakage": all(row["data_status_rows_redacted"] for row in matrix),
        "ohlcv_explicit_dates_preserved": all(row["ohlcv_all_bars_have_dates"] for row in matrix),
        "stale_qqq_not_realtime": next(r for r in matrix if r["ticker"] == "QQQ")["is_realtime"] is False,
        "gappy_spcx_detected": (next(r for r in matrix if r["ticker"] == "SPCX")["ohlcv_integrity"] or {}).get("gap_count", 0) > 0,
        "disconnected_vst_detected": next(r for r in matrix if r["ticker"] == "VST")["stream_status"] == "disconnected",
        "schwab_disabled_default_denied": schwab_default_denied,
        "license_gate_default_denied": license_gate_enforced,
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
        "# SQRC MCP 数据中心脱敏健康与质量验收报告（PR #157 升级 · 模拟验收）",
        "",
        f"- 验收模式：`{report['mode']}`（离线模拟验收，**非实时联机验收**；零密钥、零受限原始行情、零 Schwab OAuth 改动、不自动交易、不新增付费）",
        f"- 验收基准时间（UTC）：`{report['generated_at']}`",
        f"- 核心验收结论：**{'✅ 全部通过' if report['all_passed'] else '❌ 存在未通过项'}**（{sum(1 for v in report['checks'].values() if v)}/{len(report['checks'])}）",
        "",
        "## 一、6 标的模拟验收矩阵（TSLA / NVDA / SPY / QQQ / SPCX / VST）",
        "",
        "| 标的 | 数据源 | 行情时点 (`as_of`) | 接收时点 (`received_at`) | 时段 | 延迟 | 新鲜度 | 实时标记 | 断流状态 | 覆盖行数 | `data_status` 脱敏 | OHLCV 日期完整 |",
        "|---|---|---|---|---|---|---|---|---|---:|---|---|",
    ]
    for r in report["matrix"]:
        lines.append(
            f"| {r['ticker']} | `{r['source']}` ({r['source_provider']}) | {r['as_of'] or '缺失'} "
            f"| {r['received_at']} | {r['session']} | {r['delay']} | {r['freshness']} "
            f"| {'是' if r['is_realtime'] else '否'} | `{r['stream_status']}` | {r['coverage']} "
            f"| {'✅ 无行泄露' if r['data_status_rows_redacted'] else '❌'} "
            f"| {'✅' if r['ohlcv_all_bars_have_dates'] else '❌'} |"
        )

    lines += [
        "",
        "## 二、核心安全与一致性检查项",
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
        "- **推断边界**：旧快照一律标记 `is_realtime=False`；无逐笔数据时不推断机构净流入；期权链保持默认拒绝，且不把期权链成交量等同于方向性大单。",
        "- 复现命令：`python scripts/verify_mcp_data_quality.py`。不构成投资建议。",
    ]
    return "\n".join(lines) + "\n"


def main() -> None:
    report = run_acceptance_matrix()
    print(render_markdown(report))


if __name__ == "__main__":
    main()
