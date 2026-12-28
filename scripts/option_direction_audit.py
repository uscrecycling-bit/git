"""Independent read-only CLI for SQRC option data quality audit & direction re-evaluation (G01-G05).

Usage:
    python3 scripts/option_direction_audit.py \\
        --data-root /path/to/sqrc-data \\
        --date 2026-12-28 \\
        --start-et 15:00 \\
        --tickers NVDA,TSLA,IWM,SPY,QQQ,MU,META \\
        --out-dir /path/to/sqrc-data/audits/2026-12-28

Safety & governance:
- Strictly read-only on raw market data (`data_root`); never alters raw CSV/OCIM archives.
- Programmatically refuses any `--out-dir` resolving (including via symlinks) inside the public
  code repository (`repo_root` or any git repository pointing to `uscrecycling-bit/git`).
- Returns non-zero exit code (`2`) and `status = "BLOCKED"` when target-day data is missing or
  when G04 OCIM archive verification fails (unless `--allow-csv-baseline` / `--csv-only` is
  explicitly passed for pre-OCIM historical CSV baseline runs).
- Reuses `quant_lab.ocim_v3` with `PRODUCTION_WEIGHT == 0.0`.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from quant_lab.ocim_v3.constants import CLASSIFIER_VERSION, PRODUCTION_WEIGHT  # noqa: E402
from quant_lab.option_audit import AUDIT_VERSION  # noqa: E402
from quant_lab.option_audit.archive_audit import audit_private_day_archive, audit_workflow_isolation  # noqa: E402
from quant_lab.option_audit.coverage_audit import audit_quote_coverage  # noqa: E402
from quant_lab.option_audit.live_window_audit import audit_live_window_contract  # noqa: E402
from quant_lab.option_audit.reeval import (  # noqa: E402
    filter_records,
    load_causal_spot_timeline,
    load_day_records,
    reevaluate_orders,
)
from quant_lab.option_audit.schema_audit import audit_codebase_recording, audit_records_schema  # noqa: E402

assert PRODUCTION_WEIGHT == 0.0

EXIT_OK = 0
EXIT_BLOCKED = 2

COMPARISON_CSV_COLS = (
    "group_id",
    "trade_time_et",
    "underlying",
    "leg_count",
    "contract_and_legs",
    "strategy",
    "structure_code",
    "economic_class",
    "stock_tied_flag",
    "notional",
    "net_debit_credit",
    "net_delta",
    "delta_lower",
    "delta_upper",
    "dollar_delta",
    "spot_sources",
    "quote_causal_tiers",
    "old_direction",
    "old_match_status",
    "old_leg_directions",
    "new_direction",
    "direction_evidence",
    "confidence",
    "unknown_reason",
    "direction_changed",
    "newly_identified",
    "evidence_conflict",
    "conflict_reason",
    "quote_age_ms",
    "classifier_version",
)


def _fmt_pct(v: float | None) -> str:
    return "N/A" if v is None else f"{v * 100:.1f}%"


def _fmt_usd(v: float | None) -> str:
    if v is None:
        return "—"
    av = abs(v)
    if av >= 1e6:
        return f"${v / 1e6:,.2f}M"
    if av >= 1e3:
        return f"${v / 1e3:,.1f}K"
    return f"${v:,.0f}"


def _is_public_git_repo_dir(directory: Path) -> bool:
    """Return True if `directory` or any ancestor is a git repo pointing to `uscrecycling-bit/git`."""
    cur = directory
    for cand in (cur, *cur.parents):
        git_entry = cand / ".git"
        cfg_path: Path | None = None
        if git_entry.is_dir():
            cfg_path = git_entry / "config"
        elif git_entry.is_file():
            try:
                first = git_entry.read_text(encoding="utf-8", errors="replace").strip()
                if first.startswith("gitdir:"):
                    gd = (cand / first.split(":", 1)[1].strip()).resolve(strict=False)
                    cfg_path = gd / "config"
            except OSError:
                cfg_path = None
        if cfg_path and cfg_path.is_file():
            try:
                txt = cfg_path.read_text(encoding="utf-8", errors="replace").lower()
            except OSError:
                return False
            # Explicit public code repo URL patterns (never match private sqrc-data)
            if "uscrecycling-bit/git.git" in txt or "uscrecycling-bit/git\n" in txt or txt.rstrip().endswith("uscrecycling-bit/git"):
                return True
            return False
    return False


def validate_private_out_dir(out_dir: Path, repo_root: Path) -> Path:
    """Programmatically refuse writing trade-level audit artifacts into the public code repository.

    Resolves all symlinks on both `out_dir` and `repo_root` so symlink escapes into `repo_root`
    are also blocked.
    """
    out_resolved = Path(out_dir).expanduser().resolve(strict=False)
    repo_resolved = Path(repo_root).expanduser().resolve(strict=False)

    if out_resolved == repo_resolved or repo_resolved in out_resolved.parents:
        raise PermissionError(
            f"REFUSED_PUBLIC_REPO_OUTPUT: --out-dir ({out_dir} -> {out_resolved}) "
            f"resolves inside public code repository ({repo_resolved}). "
            "Trade-level audit outputs must ONLY be written to authorized private storage (sqrc-data)."
        )
    if _is_public_git_repo_dir(out_resolved):
        raise PermissionError(
            f"REFUSED_PUBLIC_REPO_OUTPUT: --out-dir ({out_dir} -> {out_resolved}) "
            "belongs to a public uscrecycling-bit/git checkout. "
            "Trade-level audit outputs must ONLY be written to authorized private storage (sqrc-data)."
        )
    return out_resolved


def run_full_audit(
    *,
    data_root: Path,
    repo_root: Path,
    day: str,
    tickers: list[str] | None = None,
    start_et: str | None = None,
    end_et: str | None = None,
    prefer_ocim: bool = True,
    allow_csv_baseline: bool = False,
    strict_csv: bool = False,
    apply_ticket_threshold: bool = True,
    live_url: str | None = None,
) -> dict[str, Any]:
    """Execute G01-G05 strictly causal read-only audit on `data_root` + `repo_root`."""
    raw_records, data_format, data_completeness = load_day_records(data_root, day, prefer_ocim=prefer_ocim)
    spot_timeline, diag_prior_spots = load_causal_spot_timeline(data_root, day)

    # Window-filtered slices for G01 schema & G02 coverage diagnostics
    window_all = filter_records(raw_records, start_et=start_et, end_et=end_et)
    window_focus = filter_records(window_all, tickers=tickers) if tickers else window_all

    g01_schema = audit_records_schema(window_all, format_kind="ocim01" if data_format == "ocim01" else "csv")
    g01_code = audit_codebase_recording(repo_root)
    g02_all = audit_quote_coverage(window_all, day=day, spot_timeline=spot_timeline, spots=diag_prior_spots)
    g02_focus = audit_quote_coverage(window_focus, day=day, spot_timeline=spot_timeline, spots=diag_prior_spots) if tickers else g02_all

    # G03 MUST receive full-day raw records so boundary companions & earlier ticks survive before pairing
    g03_all = reevaluate_orders(
        raw_records,
        spot_timeline=spot_timeline,
        start_et=start_et,
        end_et=end_et,
        tickers=None,
        apply_ticket_threshold=apply_ticket_threshold,
        data_completeness=data_completeness,
    )
    g03_focus = (
        reevaluate_orders(
            raw_records,
            spot_timeline=spot_timeline,
            start_et=start_et,
            end_et=end_et,
            tickers=tickers,
            apply_ticket_threshold=apply_ticket_threshold,
            data_completeness=data_completeness,
        )
        if tickers
        else g03_all
    )

    g04_archive = audit_private_day_archive(data_root, day, strict_csv=strict_csv)
    g04_workflow = audit_workflow_isolation(repo_root)
    g05_live = audit_live_window_contract(repo_root, live_url=live_url)

    blocked_reasons: list[str] = []
    if len(raw_records) == 0:
        blocked_reasons.append(f"NO_RECORDS_FOR_DAY:{day}")
    if prefer_ocim and not allow_csv_baseline:
        if data_format != "ocim01":
            blocked_reasons.append(f"MISSING_OCIM01_ARCHIVE:{day}(loaded={data_format})")
        elif not g04_archive["ocim_ok"]:
            blocked_reasons.append(
                f"G04_OCIM_ARCHIVE_FAILED:{','.join(g04_archive['ocim_issues'][:5])}"
            )
    if strict_csv and not g04_archive["csv_ok"]:
        blocked_reasons.append(f"G04_CSV_ARCHIVE_FAILED:{','.join(g04_archive['csv_issues'][:5])}")

    if blocked_reasons:
        status = "BLOCKED"
    elif data_completeness == "INCOMPLETE_CSV_FALLBACK":
        status = "OK_CSV_BASELINE"
    else:
        status = "OK"

    return {
        "status": status,
        "blocked_reasons": blocked_reasons,
        "audit_version": AUDIT_VERSION,
        "classifier_version": CLASSIFIER_VERSION,
        "production_weight": PRODUCTION_WEIGHT,
        "day": day,
        "window_et": {"start": start_et or "00:00", "end": end_et or "23:59:59"},
        "actual_time_range_et": g03_all["actual_time_range_et"],
        "focus_tickers": tickers or [],
        "data_format_loaded": data_format,
        "data_completeness": data_completeness,
        "full_day_raw_count": len(raw_records),
        "window_all_raw_count": len(window_all),
        "window_focus_raw_count": len(window_focus),
        "g01_schema": g01_schema,
        "g01_code_findings": g01_code,
        "g02_coverage_all": g02_all,
        "g02_coverage_focus": g02_focus,
        "g03_reeval_all": {k: v for k, v in g03_all.items() if k != "comparisons"},
        "g03_reeval_focus": {k: v for k, v in g03_focus.items() if k != "comparisons"},
        "g04_archive": g04_archive,
        "g04_workflow": g04_workflow,
        "g05_live_window": g05_live,
        "_comparisons_all": g03_all["comparisons"],
        "_comparisons_focus": g03_focus["comparisons"],
    }


def write_comparisons_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as fh:
        w = csv.DictWriter(fh, fieldnames=list(COMPARISON_CSV_COLS), extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow(r)


def render_markdown_report(result: dict[str, Any], *, include_trade_samples: bool = True) -> str:
    """Render comprehensive Chinese G01-G05 audit report."""
    day = result["day"]
    win = result["window_et"]
    act = result.get("actual_time_range_et") or {"start": "", "end": ""}
    t_all = result["g03_reeval_all"]["totals"]
    t_foc = result["g03_reeval_focus"]["totals"]
    clean_all = result["g03_reeval_all"]["cleaning_summary"]
    diff_all = result["g03_reeval_all"]["grouping_and_filter_diff"]
    cov_all = result["g02_coverage_all"]
    g04 = result["g04_archive"]
    g04_wf = result["g04_workflow"]
    g05 = result["g05_live_window"]
    rt8765 = g05.get("runtime_8765_probe") or {"status": "NOT_PROBED"}

    L: list[str] = [
        f"# SQRC 期权大单录制与方向识别独立验收报告（{day}，请求窗口 ET {win['start']}–{win['end']}）",
        "",
        f"> 运行状态：**`{result['status']}`**"
        + (f"（阻塞原因：`{'；'.join(result['blocked_reasons'])}`）" if result.get("blocked_reasons") else ""),
        f"> 审计工具版本：`{result['audit_version']}` · 复用分类器：`{result['classifier_version']}` · `PRODUCTION_WEIGHT = {result['production_weight']}`",
        f"> 数据格式：`{result['data_format_loaded']}` · 完整度标签：**`{result['data_completeness']}`** · 实际覆盖时段：ET `{act.get('start') or 'N/A'}`–`{act.get('end') or 'N/A'}`",
        f"> 记录规模：当日原始 {result['full_day_raw_count']:,} 条（清洗保留 {clean_all['valid_kept']:,} / 剔除 {clean_all['excluded_total']:,}）· 窗口原始 {result['window_all_raw_count']:,} 条 · 重点标的 {result['window_focus_raw_count']:,} 条",
        "> **口径声明**：识别覆盖率 ≠ 真实准确率；无交易所原生主动方真值前，准确率严格标注 **N/A**。旧系统对比仅在存在真实已记录旧标签的可比子集上计算，绝不反推伪造旧方向。本报告仅用于独立质检与研究观察，不构成投资建议。",
        "",
        "---",
        "",
        "## 一、核心指标总览（窗口全市场 vs 重点标的）",
        "",
        "| 指标 | 窗口全市场 | 重点标的（" + (", ".join(result["focus_tickers"]) or "全部") + "） |",
        "|---|---:|---:|",
        f"| 阈值过滤前（组 / 腿 / 金额） | {diff_all['window_pre_filter_groups']:,} / {diff_all['window_pre_filter_legs']:,} / {_fmt_usd(diff_all['window_pre_filter_notional'])} | {result['g03_reeval_focus']['grouping_and_filter_diff']['window_pre_filter_groups']:,} / {result['g03_reeval_focus']['grouping_and_filter_diff']['window_pre_filter_legs']:,} / {_fmt_usd(result['g03_reeval_focus']['grouping_and_filter_diff']['window_pre_filter_notional'])} |",
        f"| 阈值过滤后（入围腿 / 订单 / 金额） | {t_all['raw_legs']:,} / {t_all['orders']:,} / {_fmt_usd(t_all['gross_notional'])} | {t_foc['raw_legs']:,} / {t_foc['orders']:,} / {_fmt_usd(t_foc['gross_notional'])} |",
        f"| 固定原始腿口径·新版识别覆盖率 | {_fmt_pct(t_all['raw_leg_identified_coverage'])} | {_fmt_pct(t_foc['raw_leg_identified_coverage'])} |",
        f"| 可比单腿子集·原系统覆盖率（笔数 / 金额，n={t_all['comparable_orders']:,} / {t_foc['comparable_orders']:,}） | {_fmt_pct(t_all['old_count_coverage_comparable'])} / {_fmt_pct(t_all['old_notional_coverage_comparable'])} | {_fmt_pct(t_foc['old_count_coverage_comparable'])} / {_fmt_pct(t_foc['old_notional_coverage_comparable'])} |",
        f"| 新版 OCIM V3 全量识别覆盖率（笔数 / 金额） | {_fmt_pct(t_all['new_count_coverage'])} / {_fmt_pct(t_all['new_notional_coverage'])} | {_fmt_pct(t_foc['new_count_coverage'])} / {_fmt_pct(t_foc['new_notional_coverage'])} |",
        f"| 单腿识别覆盖率（笔数 / 金额） | {_fmt_pct(t_all['single_leg_count_coverage'])} / {_fmt_pct(t_all['single_leg_notional_coverage'])} | {_fmt_pct(t_foc['single_leg_count_coverage'])} / {_fmt_pct(t_foc['single_leg_notional_coverage'])} |",
        f"| 组合订单识别覆盖率（笔数 / 金额） | {_fmt_pct(t_all['combo_count_coverage'])} / {_fmt_pct(t_all['combo_notional_coverage'])} | {_fmt_pct(t_foc['combo_count_coverage'])} / {_fmt_pct(t_foc['combo_notional_coverage'])} |",
        f"| 可比子集·新增可识别订单数（原不明→新有效） | {t_all['newly_identified_comparable']:,} | {t_foc['newly_identified_comparable']:,} |",
        f"| 可比子集·新旧口径分歧订单数（方向翻转或因果不支持） | {t_all['disagreements_comparable']:,} | {t_foc['disagreements_comparable']:,} |",
        f"| 可比子集·方向变更总订单数 | {t_all['direction_changed_comparable']:,} | {t_foc['direction_changed_comparable']:,} |",
        f"| 真实盘口覆盖率（有买/卖价） | {_fmt_pct(cov_all['overall']['bid_ask_rate'])} | {_fmt_pct(result['g02_coverage_focus']['overall']['bid_ask_rate'])} |",
        f"| 因果有效盘口率（`CAUSAL_OK`，≤1500ms 且非回退） | {_fmt_pct(cov_all['overall']['causal_ok_rate'])} | {_fmt_pct(result['g02_coverage_focus']['overall']['causal_ok_rate'])} |",
        f"| 张数守恒核验（无重复分配腿） | {'✅ 通过' if result['g03_reeval_all']['conservation_ok'] else '❌ 异常'} | {'✅ 通过' if result['g03_reeval_focus']['conservation_ok'] else '❌ 异常'} |",
        "",
        "---",
        "",
        "## 二、G01 原始数据录制完整性检查",
        "",
        "### 2.1 数据字段覆盖明细",
        "",
        "| 域 | 检查项 | 状态 | 覆盖率 | Alpaca / 架构边界说明 |",
        "|---|---|---|---:|---|",
    ]
    for dom, items in result["g01_schema"]["domains"].items():
        for it in items:
            L.append(
                f"| {dom} | `{it['field']}` | {it['status']} | {_fmt_pct(it['present_rate'])} | `{it['boundary']}` |"
            )

    L += ["", "### 2.2 代码级录制缺陷核查", ""]
    for f in result["g01_code_findings"]:
        L.append(f"- **[{f['severity']}] `{f['id']}` (`{f['file']}`)**：{f['issue']} → **最小修改建议**：{f['fix']}")

    L += [
        "",
        "---",
        "",
        "## 三、G02 盘口覆盖率与数据质量诊断",
        "",
        f"- **记录清洗状态**：`{clean_all.get('clean_truth_status', 'CLEAN')}`（撤单撤销原单 `{clean_all.get('revoked_original_by_cancel', 0)}`，更正替换 `{clean_all.get('replaced_by_correction', 0)}`，未关联撤单/更正 `{clean_all.get('unresolved_cancels', 0)}/{clean_all.get('unresolved_corrections', 0)}`）",
        f"- **延迟分布（ms）**：样本 {cov_all['latency_ms']['count']:,}，全量 p50=`{cov_all['latency_ms']['p50_all']}` / p90=`{cov_all['latency_ms']['p90_all']}` / p99=`{cov_all['latency_ms']['p99_all']}`；因果非负 p50=`{cov_all['latency_ms']['p50_causal_nonneg']}` / p90=`{cov_all['latency_ms']['p90_causal_nonneg']}`",
        f"- **关键异常计数**：成交后报价泄漏 `{cov_all['anomalies']['post_trade_quote_leak_count']}`，早报价迟收到 `{cov_all['anomalies']['early_quote_late_receive_count']}`，禁止回退源（REST/EWMA）`{cov_all['anomalies'].get('fallback_quote_disallowed_count', 0)}`，未验证报价源 `{cov_all['anomalies'].get('unverified_quote_source_count', 0)}`，旧毫秒键碰撞多余行 `{cov_all['anomalies']['legacy_ms_key_collision_extra_rows']}`（{cov_all['anomalies']['legacy_ms_key_collision_groups']} 组），小额组合腿保留 `{cov_all['anomalies']['small_multileg_below_threshold_count']}`",
        f"- **因果分层统计（G02）**：" + ("；".join(f"`{k}`={v}" for k, v in cov_all.get("causal_tiers", {}).items()) or "无"),
        "",
        "### 3.1 按 DTE 分组盘口覆盖率",
        "",
        "| DTE 分组 | 笔数 | 金额 | 有 Bid/Ask | 因果 `CAUSAL_OK` | 缺报价 | 缺时间戳 | 过期 (>1500ms) | 成交后泄漏 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for k, b in cov_all["by_dte"].items():
        L.append(
            f"| {k} | {b['count']:,} | {_fmt_usd(b['notional'])} | {_fmt_pct(b['bid_ask_rate'])} | {_fmt_pct(b['causal_ok_rate'])} | "
            f"{b['missing_quote_count']} | {b['missing_ts_count']} | {b['stale_quote_count']} | {b['future_quote_count']} |"
        )

    L += [
        "",
        "### 3.2 按价内外程度（Moneyness）分组盘口覆盖率",
        "",
        "| 价内外分组 | 笔数 | 金额 | 有 Bid/Ask | 因果 `CAUSAL_OK` | 缺报价 | 过期 | 成交后泄漏 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for k, b in cov_all["by_moneyness"].items():
        L.append(
            f"| {k} | {b['count']:,} | {_fmt_usd(b['notional'])} | {_fmt_pct(b['bid_ask_rate'])} | {_fmt_pct(b['causal_ok_rate'])} | "
            f"{b['missing_quote_count']} | {b['stale_quote_count']} | {b['future_quote_count']} |"
        )

    L += [
        "",
        "### 3.3 按单腿 vs 多腿分组",
        "",
        "| 类别 | 笔数 | 金额 | 有 Bid/Ask | 因果 `CAUSAL_OK` |",
        "|---|---:|---:|---:|---:|",
    ]
    for k, b in cov_all["by_leg_kind"].items():
        L.append(f"| {k} | {b['count']:,} | {_fmt_usd(b['notional'])} | {_fmt_pct(b['bid_ask_rate'])} | {_fmt_pct(b['causal_ok_rate'])} |")

    L += [
        "",
        "### 3.4 按标的分标的多空金额、净 Delta 与盘口覆盖（重点 / 前 15 大标的）",
        "",
        "| 标的 | 订单数 | 总金额 | BULL | BEAR | NEUT | UNKNOWN | 已知净Delta(股) | 已知DollarDelta | 因果盘口率 | 可比新增 | 可比分歧 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    show_tickers = list(result["focus_tickers"]) if result["focus_tickers"] else list(result["g03_reeval_all"]["by_ticker"])[:15]
    for t in show_tickers:
        s = result["g03_reeval_all"]["by_ticker"].get(t)
        c = cov_all["by_ticker"].get(t, {})
        if not s:
            L.append(f"| **{t}** | 0 | $0 | $0 | $0 | $0 | $0 | 0 | $0 | N/A | 0 | 0 |")
            continue
        L.append(
            f"| **{t}** | {s['orders']} | {_fmt_usd(s['gross_premium'])} | {_fmt_usd(s['bull_notional'])} | {_fmt_usd(s['bear_notional'])} | "
            f"{_fmt_usd(s['neut_notional'])} | {_fmt_usd(s['unknown_notional'])} | {s['net_delta_known']:+,.0f} | "
            f"{_fmt_usd(s['dollar_delta_known'])} | {_fmt_pct(c.get('causal_ok_rate'))} | {s['newly_identified_comparable']} | {s['disagreements_comparable']} |"
        )

    L += [
        "",
        "---",
        "",
        "## 四、G03 策略分布与无法识别原因统计",
        "",
        "- **策略分布**：" + ("；".join(f"`{k}`={v}" for k, v in list(result["g03_reeval_all"]["strategy_counts"].items())[:16]) or "无"),
        "- **UNKNOWN 原因 Top**：" + ("；".join(f"`{k}`={v}" for k, v in list(result["g03_reeval_all"]["unknown_reasons"].items())[:12]) or "无"),
        "- **因果盘口门禁拒收分布**：" + ("；".join(f"`{k}`={v}" for k, v in list(result["g03_reeval_all"]["causal_quote_rejections"].items())[:12]) or "无"),
        "",
        "---",
        "",
        "## 五、G04 私库归档与工作流验收",
        "",
        f"- **归档通过状态**：`ocim_ok={g04['ocim_ok']}`，`csv_ok={g04['csv_ok']}`，`strict_csv={g04['strict_csv']}`，`overall_ok={g04['ok']}`",
        f"- **文件存在性**：`option_trades`={g04['presence']['option_trades_csv']}，`option_tickets`={g04['presence']['option_tickets_csv']}，`darkpool_trades`={g04['presence']['darkpool_trades_csv']}，`ocim_manifest`={g04['presence']['ocim_manifest']}，`ocim_quality`={g04['presence']['ocim_quality']}",
        f"- **工作流检查（`option-trades-store.yml`）**：50 MB 护栏=`{g04_wf.get('has_50mb_guard')}`，删除陈旧分片暂存=`{g04_wf.get('has_git_add_deletions')}`，推送 rebase 重试=`{g04_wf.get('has_rebase_retry')}`，期权/暗池/OI 独立拆分 Job=`{g04_wf.get('has_split_jobs')}`",
        f"- **OCIM 归档问题**：" + ("；".join(g04["ocim_issues"]) or "无"),
        f"- **CSV 归档问题**：" + ("；".join(g04["csv_issues"]) or "无"),
        f"- **工作流问题**：" + ("；".join(g04_wf.get("issues", [])) or "无"),
        "",
        "---",
        "",
        "## 六、G05 实时看盘系统（SQRC 看盘 · 端口 8765）验收",
        "",
        f"- **静态合约审计（`static_contract_audit`）**：达标 `{g05['pass_count']} / {g05['total_items']}`；UNKNOWN 必带原因字段：`{g05['unknown_always_has_reason_in_payload']}`",
        f"- **实时 8765 探测（`runtime_8765_probe`）**：状态 **`{rt8765.get('status')}`**（{rt8765.get('reason') or ('抽检 ' + str(rt8765.get('sample_orders_checked', 0)) + ' 单')}）",
        "",
        "| 验收项 | Payload 输出 | 前端渲染 | 缺失字段/组件 |",
        "|---|---|---|---|",
    ]
    for it in g05["items"]:
        miss = ", ".join(it["payload_missing"] + ([] if it["ui_rendered"] else [f"ui:{x}" for x in it["ui_tokens_missing"]])) or "—"
        L.append(
            f"| {it['label']} (`{it['item']}`) | {'✅' if it['payload_ok'] else '❌'} | {'✅' if it['ui_rendered'] else '❌'} | {miss} |"
        )

    if include_trade_samples and result["_comparisons_focus"]:
        L += [
            "",
            "---",
            "",
            "## 七、重点标的逐票新旧对比抽样（完整明细见同目录 CSV）",
            "",
            "| 时间(ET) | 标的 | 策略 | 金额 | 原方向(状态) | 新方向 | 证据/置信度 | 变更/分歧 | 原因 |",
            "|---|---|---|---:|---|---|---|---|---|",
        ]
        for row in result["_comparisons_focus"][:40]:
            flag = row["conflict_reason"] if row["evidence_conflict"] else ("CHANGED" if row["direction_changed"] else "SAME_OR_NA")
            L.append(
                f"| {row['trade_time_et']} | {row['underlying']} | {row['strategy']} | {_fmt_usd(row['notional'])} | "
                f"{row['old_direction']} ({row['old_match_status']}) | **{row['new_direction']}** | {row['direction_evidence']} ({row['confidence']:.2f}) | "
                f"{flag} | {row['unknown_reason'] or 'OK'} |"
            )

    L += ["", "仅供研究与数据质量验收，不构成投资建议。", ""]
    return "\n".join(L)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="SQRC 期权数据质量检查与方向独立复算工具（只读，G01-G05）")
    ap.add_argument("--data-root", type=Path, required=True, help="授权私库 sqrc-data 本地路径")
    ap.add_argument("--repo-root", type=Path, default=ROOT, help="代码库 uscrecycling-bit/git 路径")
    ap.add_argument("--date", required=True, help="交易日期 YYYY-MM-DD")
    ap.add_argument("--tickers", default="", help="逗号分隔标的列表，例如 NVDA,TSLA,IWM,SPY,QQQ,MU,META")
    ap.add_argument("--start-et", default=None, help="美东开始时间 HH:MM[:SS]")
    ap.add_argument("--end-et", default=None, help="美东结束时间 HH:MM[:SS]")
    ap.add_argument("--out-dir", type=Path, default=None, help="输出目录（须为授权私库路径，严禁指向公开代码库）")
    ap.add_argument("--csv-only", action="store_true", help="强制从 option_trades CSV 复算（视为历史 CSV 基线）")
    ap.add_argument("--allow-csv-baseline", action="store_true", help="允许对缺失 OCIM-01 的历史日期以 CSV 基线口径返回 0")
    ap.add_argument("--strict-csv", action="store_true", help="将缺失 option_trades/option_tickets CSV 也视为 G04 失败")
    ap.add_argument("--no-ticket-threshold", action="store_true", help="调试用：关闭配对后分级大单门槛过滤")
    ap.add_argument("--live-url", default=None, help="可选：只读探测本地 8765 实时端点（例如 http://127.0.0.1:8765/data）")
    args = ap.parse_args(argv)

    validated_out_dir: Path | None = None
    if args.out_dir is not None:
        try:
            validated_out_dir = validate_private_out_dir(args.out_dir, args.repo_root)
        except PermissionError as exc:
            print(str(exc), file=sys.stderr)
            return EXIT_BLOCKED

    tickers = [x.strip().upper() for x in args.tickers.split(",") if x.strip()]
    res = run_full_audit(
        data_root=args.data_root,
        repo_root=args.repo_root,
        day=args.date,
        tickers=tickers or None,
        start_et=args.start_et,
        end_et=args.end_et,
        prefer_ocim=not args.csv_only,
        allow_csv_baseline=bool(args.allow_csv_baseline or args.csv_only),
        strict_csv=bool(args.strict_csv),
        apply_ticket_threshold=not args.no_ticket_threshold,
        live_url=args.live_url,
    )

    if validated_out_dir is not None:
        validated_out_dir.mkdir(parents=True, exist_ok=True)
        write_comparisons_csv(validated_out_dir / f"comparisons_all_{args.date}.csv", res["_comparisons_all"])
        if tickers:
            write_comparisons_csv(validated_out_dir / f"comparisons_focus_{args.date}.csv", res["_comparisons_focus"])
        summary = {k: v for k, v in res.items() if not k.startswith("_")}
        (validated_out_dir / f"audit_summary_{args.date}.json").write_text(
            json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n"
        )
        (validated_out_dir / f"audit_report_{args.date}.md").write_text(
            render_markdown_report(res), encoding="utf-8", newline="\n"
        )

    t = res["g03_reeval_all"]["totals"]
    print(
        f"AUDIT {args.date} [{res['status']}] ({res['data_format_loaded']}/{res['data_completeness']}) "
        f"| legs={t['raw_legs']} orders={t['orders']} comparable={t['comparable_orders']} "
        f"| old_cov_comp={_fmt_pct(t['old_count_coverage_comparable'])} new_cov={_fmt_pct(t['new_count_coverage'])} "
        f"| newly_id={t['newly_identified_comparable']} diff={t['disagreements_comparable']}"
    )
    return EXIT_BLOCKED if res["status"] == "BLOCKED" else EXIT_OK


if __name__ == "__main__":
    raise SystemExit(main())
