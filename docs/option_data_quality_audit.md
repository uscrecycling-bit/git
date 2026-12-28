# SQRC 期权大单录制与方向识别独立验收工具说明（G01–G05）

> 状态：**只读质检与独立复算工具（`PRODUCTION_WEIGHT = 0.0`）**  
> 分支：`google-antigravity/option-data-quality-audit`  
> 治理边界：不修改 `main`、不修改封存研究模型、不重复开发 Grok Bot 的 OCIM V3 分类器、不新开 OPRA 连接、不新增付费订阅、不自动交易。原始逐笔数据与逐票复算报告仅写入授权私库 `uscrecycling-bit/sqrc-data`，CLI 在代码层强制校验并拒绝指向本公开代码库的路径（含符号链接穿透）。

---

## 一、模块结构

| 任务 | 模块 | 职责（只读 / 零权重） |
|---|---|---|
| **因果门禁** | `quant_lab/option_audit/causality.py` | G02/G03 共享统一严格因果门禁：精确纳秒整数解析（`parse_strict_int`，杜绝 `float` 精度丢失导致 `+1ns` 泄漏）；`evaluate_causal_quote` 强制已知原始 WS 来源白名单（不默认 `raw_nbbo`），区分 `REALTIME_CAUSAL_VERIFIED` 与 `EVENT_TIME_ONLY_RECEPTION_UNVERIFIED`，拦截 `quote_ts > execution_ts`、`quote_received_at > trade_received_at`、`rest_snapshot_fallback`/`ewma_fallback`/`unverified_source`；`resolve_causal_spot` 仅接受独立显式 `spot_asof <= execution_ts`（绝不用 `quote_ts`/`greeks_asof`/`option_tickets`/收盘价回填）；`evaluate_causal_greeks` 强制显式 `greeks_asof <= execution_ts` |
| **G01** | `quant_lab/option_audit/schema_audit.py` | 检查成交 / 盘口 / 风险与 OI 三大域字段完整率；静态检测录制端已知缺陷（不编造数据商未提供的字段） |
| **G02** | `quant_lab/option_audit/coverage_audit.py` | 复用 `causality.py`，按标的、DTE 分桶、价内外程度（Moneyness）、单腿/多腿统计真实盘口覆盖率、实时因果已验证率与 `EVENT_TIME_ONLY` 分层；检测成交后报价泄漏、早报价迟收到、未验证报价源、旧毫秒键碰撞、延迟分位 |
| **G03** | `quant_lab/option_audit/reeval.py` | 只读独立复算程序：配对前撤销/替换撤单与更正指向的原交易（无关联 ID 时标 `UNRESOLVED_CANCEL_CORRECTION`）；严格区分 `stock_tied` 条件期权腿（保持 100 倍合约乘数，缺股票腿保持 `UNKNOWN`）与真实股票腿（`right == "S"`，1 股）；O(1) 无截断每合约最后不同价 Tick 追踪；配对后按实际分配张数套用分级门槛（个股 `$250k` / 指数 ETF `$1M`）；旧基线仅限真实 `STANDALONE` 独立单对比（`COMBO_LEG` 标 `NON_COMPARABLE_COMBO_LEG`），缺失标 `OLD_UNAVAILABLE`、冲突标 `OLD_AMBIGUOUS`，明确标注 `accuracy = "N/A"` |
| **G04** | `quant_lab/option_audit/archive_audit.py` | 兼容 PR #356（zstd Parquet 与 gzip JSONL），校验分片 `< 100 MB` 与 `<= 50 MiB`、分片连续性、跨片零重复 `event_key`、manifest 必备表完整、SHA-256 / 字节数 / 行数、`option_ocim_quality/<day>.json` 校验和与计数一致性、跨表（`trades` vs `match`）时间范围与交易日一致性、`ocim_ok` / `csv_ok` 分离及工作流隔离状态 |
| **G05** | `quant_lab/option_audit/live_window_audit.py` | 显式分离 `static_contract_audit`（`apply_classification` 载荷与 `scripts/live_window.html` 模板及 UNKNOWN 原因检查）与 `runtime_8765_probe`（未指定 `--live-url` 时明确标注 `NOT_PROBED`，绝不将静态检查冒充 8765 实时验证） |
| **CLI** | `scripts/option_direction_audit.py` | 端到端一键只读验收入口；强制校验 `--out-dir`（防公开库/符号链接误写）；目标日缺数或 G04 归档失败时标注 `status = "BLOCKED"` 并以非零码 `2` 退出 |

---

## 二、用法示例（原始输出仅指向授权私库目录）

```bash
python3 scripts/option_direction_audit.py \
  --data-root /path/to/sqrc-data \
  --date 2026-12-28 \
  --start-et 15:00 \
  --tickers NVDA,TSLA,IWM,SPY,QQQ,MU,META \
  --out-dir /path/to/sqrc-data/audits/2026-12-28
```

若需对历史无 OCIM-01 归档日期（如 `2026-12-24`）跑 `INCOMPLETE_CSV_FALLBACK` 基线对比，须显式加 `--allow-csv-baseline`；若需在本地机器同时探测正在运行的 8765 看盘接口，可加 `--live-url http://127.0.0.1:8765/data`。

---

## 三、代码级已知缺陷与最小修改建议（交由对应负责 Agent 处理）

1. **[P0 · Codex 录制] `scripts/option_side_recorder.py` `_ocim01_capture` 中 `companion or True` 导致存储膨胀**：使监控标的大量小额成交进入 `ocim01`，引发历史 `sides.enc` 膨胀与旧单文件 `jsonl.gz` 超 100 MB。**最小修改原则**：按用户“先完整保留候选腿”要求，**不得盲目删除 `or True`**；应先在 PR #356（zstd Parquet + 分片 + 索引化 `quote_window`）落地后实测真实小额伴随腿丢失率与磁盘占用，再决定是否引入可验证的条件收敛策略。
2. **[P0 · Codex 录制] `scripts/option_side_recorder.py` `quote_events` 内存截断（20,000 → 12,000）**：盘中高频时段丢弃早盘/午盘 ±2s 盘口上下文。**最小修改**：推进持久化原始报价日志方案（注：PR #345 当前仍存在加密字节流与 JSON 不兼容、全量重读等未结 P0 审查意见，须先完成修复复审后再评估合并）。
3. **[P0 · Codex 录制] `quant_lab/live_nbbo.py` `PREWARM_DTE_MAX = 60` 与 `PREWARM_STRIKE_BAND = 0.15`**：系统性排除远期（>60 DTE，如季月/LEAPS）与深度价内/价外（>±15%）合约的快照预热。**最小修改**：不新开 OPRA 连接，在现有 1,000 订阅槽内增加大单触发即刻晋升机制及远期高成交额轮询槽。
4. **[P0 · Grok/Claude 看盘] `quant_lab/live_tape.py` REST snapshot 成交后报价泄漏**：`REST_SNAPSHOT_MAX_AGE_S = 120.0` 下，`judge()` 与 `_overlay_ocim01_rest_fallback()` 允许 `quote_ts > execution_ts` 的成交后快照进入原始 `bid/ask/quote_ts`。**最小修改**：强制 `quote_ts <= execution_ts` 且非回退源才可写入原始盘口并参与方向判断，晚于成交的快照仅存入诊断字段 `post_trade_quote`。
5. **[P0 · Grok 组合拆分] `quant_lab/live_tape.py` 多组合同毫秒折叠**：当 `classify_rows` 返回多组不交组合（`len(classified) > 1`）时被压成单条 `COMPETING_CANDIDATES`；叠加 PR #351（exact cover）后，应按每个不交 `PairGroup` 独立输出票据。
6. **[P0 · Codex 归档隔离] `option-trades-store.yml` 串行阻塞**：`main` 当前期权/暗池/OI 共享单个 `store` Job；拆分隔离方案 PR #353 当前仍处于第 2 轮 `REVISE` 审查中，待独立审查通过并合并后复验。
7. **[P1 · Claude/Grok 看盘 8765] `quant_lab/ocim_v3/live.py` + `scripts/live_window.html`**：`apply_classification` 未将 `quote_age_ms`、`net_debit_credit`、`net_delta`、`dollar_delta`、`direction_source`、`classified_at` 透传到前端订单卡片，且前端未渲染 `net_delta` / `dollar_delta`（需待本地 8765 运行态实测复核）。

仅供研究与数据质量验收，不构成投资建议。
