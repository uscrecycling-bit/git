# SQRC MCP 数据中心脱敏健康与质量验收报告（PR #159 复审修复 · 模拟验收）

- 验收模式：`simulated_offline_acceptance`（离线模拟验收，**非实时联机验收**；零密钥、零受限原始行情、零 Schwab OAuth 改动、不自动交易、不新增付费）
- 验收基准时间（UTC）：`2026-12-21T15:30:00Z`
- 核心验收结论：**✅ 全部通过**（13/13）

## 一、6 标的模拟验收矩阵（TSLA / NVDA / SPY / QQQ / SPCX / VST）

| 标的 | 数据源 | 复权口径 | 行情时点 (`as_of`) | 接收时点 (`received_at`) | 时段 | 延迟 | 新鲜度 | 实时标记 | 断流状态 | 覆盖行数 | `data_status` 脱敏 |
|---|---|---|---|---|---|---|---|---|---|---:|---|
| TSLA | `data/kline/TSLA.csv` (repository) | `adjusted` | 2026-12-18 | 2026-12-21T15:30:00Z | closed_daily_snapshot | daily_snapshot | fresh | 否 | `not_streaming` | 5 | ✅ 无行泄露 |
| NVDA | `data/kline/NVDA.csv` (repository) | `unknown` | 2026-12-18 | 2026-12-21T15:30:00Z | closed_daily_snapshot | daily_snapshot | fresh | 否 | `not_streaming` | 5 | ✅ 无行泄露 |
| SPY | `yahoo_finance:SPY` (yahoo_finance) | `unknown` | 2026-12-18 | 2026-12-21T15:30:00Z | closed_daily_snapshot | daily_snapshot | fresh | 否 | `not_streaming` | 5 | ✅ 无行泄露 |
| QQQ | `data/kline/QQQ.csv` (repository) | `adjusted` | 2026-12-11 | 2026-12-21T15:30:00Z | closed_daily_snapshot | daily_snapshot | stale | 否 | `stale_snapshot` | 4 | ✅ 无行泄露 |
| SPCX | `data/kline/SPCX.csv` (repository) | `unknown` | 2026-12-18 | 2026-12-21T15:30:00Z | closed_daily_snapshot | daily_snapshot | gappy | 否 | `gap_detected` | 4 | ✅ 无行泄露 |
| VST | `alpaca:stream:VST` (repository) | `unknown` | 2026-12-18T14:00:00Z | 2026-12-21T15:30:00Z | regular | unavailable | missing | 否 | `disconnected` | 0 | ✅ 无行泄露 |

## 二、核心安全、日历与一致性检查项

| 检查项 | 结果 |
|---|---|
| `multi_agent_same_snapshot_id_across_different_received_at` | ✅ 通过 |
| `snapshot_id_changes_on_data_mutation` | ✅ 通过 |
| `default_deny_blocks_new_agent_before_reader_call` | ✅ 通过 |
| `future_event_and_heartbeat_rejected` | ✅ 通过 |
| `unbound_provider_no_spoofing` | ✅ 通过 |
| `data_status_zero_row_leakage` | ✅ 通过 |
| `ohlcv_explicit_dates_preserved` | ✅ 通过 |
| `single_day_gap_spcx_fails_valid` | ✅ 通过 |
| `stale_qqq_not_realtime` | ✅ 通过 |
| `disconnected_vst_detected` | ✅ 通过 |
| `unknown_adjustment_not_default_true` | ✅ 通过 |
| `schwab_disabled_default_denied` | ✅ 通过 |
| `no_institutional_flow_overclaim` | ✅ 通过 |

## 三、边界声明

- **联机限制**：本报告基于离线模拟数据验收契约；真实多客户端联机验收与 Schwab 实时接入须在 Codex #156 OAuth 与上游许可通过后单独执行。
- **推断边界**：旧快照/未来时间戳一律 `is_realtime=False`；未知复权标为 `unknown`；无逐笔不推断机构净流入；期权链默认拒绝且不把期权链成交量当大单。
- 复现命令：`python scripts/verify_mcp_data_quality.py`。不构成投资建议。
