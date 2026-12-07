# SQRC V2.0 现状审计与差距表（任务 40）

2026-12-07，Claude（AQMRE 负责人）。只读审计：代码以 main `d13f6ba` 为准，工作流状态取自 GitHub Actions 最近 10 次运行。“缺”都对应后续任务编号。

## 一句话
数据层和每日产出已经很全，**短板在“科学验证 → 晋级”这条线**：大量研究脚本各自写统计、各自判显著，结果没有统一登记，所以到今天只有 3 个 ✅ 因子，且没有一个走过封存段复核。AQMRE 门 1（统计库、登记表、试验预算、基准、`run_study`、批量检验）就是补这条线；其余缺口按阶段门排。

## 1. 十大专业功能系统（以 PR #84 V2.0 框架为准）

| 系统 | 现有（路径） | 自动运行 | 缺什么 | 建议 | 任务 |
|---|---|---|---|---|---|
| Data 数据 | `scripts/fetch_price_cache.py`、`build_repo_tables.py`、`price-data.yml`、`darkpool.yml`、`options-*.yml`、`occ-data.yml`、`fundamentals-macro.yml`、`ssd/`、`data_watchdog.py` | ✅ 每日 / 每 6 小时 | 主力资金重点池只有约 67 天（#83）；基本面 PIT 来源列（#77/#74 未合）；小时线未采集；借券成本无 | 复用；补档优先重点池 | #77、#74、Codex 资金补档 / 小时线 |
| Market Regime 市场状态 | `quant_lab/regime.py`（趋势 × 波动 × 期限 × 广度标签）、`sbi.py`（幸运模型 9 仪表盘）、`unified_model/gate.py` | ✅ 随共振榜每日 | 没有概率化的状态模型（HMM）；状态标签未用于分层检验 | 复用 regime 作分层；HMM 进门 2 | 46（门 2） |
| Multi-Factor 多因子 | `candidate_factors.py`、`extra_factors.py`、`factors.py`、`examples/51_simons_ic_monthly.py`、`monthly_ic_data_center.py`、`pro_model.py` | 🟡 每月 IC（月 6 日） | 因子检验口径各异，只有每月 IC 进了登记表；日频批量检验刚建 | 统一走 `run_study` + `alpha_batch.py` | 43 ✅ 首轮已建 |
| TA 技术分析 | `indicators.py`、`resonance.py`、`levels.py`、`scanners.py`、`ta_research.py`、`scripts/resonance_board.py`、`kline-patterns.yml` | ✅ 每日共振榜 | 技术规则大多未经统一检验（观察 0 票）；RSI 有 4 处实现 | 规则作为假设进 43；指标合并到 `indicators.py` | 43、40-重复 |
| Money Flow 资金 | `flow_signals.py`、`dp_position.py`、`dix.py`、`scripts/build_darkpool.py`、`flow-backfill.yml` | ✅ 每日 / 回补中 | 资金覆盖不足 1 年，无法做统一检验（任务 16 等覆盖 ≥90%） | 先补数据再检验 | Codex 补档 → 43 |
| Forecast 预测 | `direction_forecast.py`、`forecast.py`、`examples/37_p0_forecast.py`、`simons_evolution/forecast_review.py` | 🟡 see_daily 从未运行 | 没有统一的概率校准；Brier 有 3 处实现；基准（历史概率）刚建 | 用 `mre.probability` + `mre.baselines` | 46（门 1 基准 ✅，门 2 校准） |
| Backtesting 回测 | `backtest.py`、`backtest_utils.py`、`event_study.py`、`event_labels.py`、`overfit.py`、`research_protocol.run_study` | 🟡 backtest.yml 最近失败 | 56 个 examples 各自写回测，只有少数接 split_cohorts；没有统一登记 | 新研究一律 `run_study`；旧结论按需重跑登记 | 41 ✅、43 |
| Portfolio 组合 | `allocation.py`、`scripts/paper_portfolio.py`、`paper_trading.py`、`model_arena.py` | ✅ 模拟盘每日 | 没有优化器（Markowitz / HRP / 风险平价）；协方差收缩刚有 | 门 3（≥3 个因子过关）再做 | 门 3 |
| Risk 风险 | `unified_model/discipline.py`（1% 风险、8% 止损）、ATR 止损（3 处实现） | ✅ 随模拟盘 | 无 VaR / CVaR / 回撤预算；ATR 重复 | 门 3；ATR 合并 | 门 3、40-重复 |
| Self-Evolution 自我进化 | `simons_evolution/`（候选验证、错误学习、预测复盘、权重登记、升级生命周期）、`aoe/`、`see_*.yml` | 🟡 see_daily / see_weekly 新加、待首跑；see_monthly 失败（导入错误，已修） | 错误学习没有自动生成研究任务；晋级没接登记表 | 晋级只认 `research_protocol.promotable` + 封存段复核 | 45、44 |

## 2. AQMRE 六个方向

| 方向 | 现状 | 缺 | 门 |
|---|---|---|---|
| 数学与统计规律 | ✅ `quant_lab/mre/`：IC/ICIR/衰减、分组单调、换手、NW、块自助法、滚动分位、多重检验、DSR/PBO、Ledoit–Wolf | — | 1 |
| Alpha 因子发现 | ✅ `run_study` + `alpha_batch.py` 首轮（经典技术 17、候选 TA/MA 11、暗池、基本面） | 因子交互、新因子假设（Muse 假设书未到） | 1→2 |
| 统计套利 | ❌ | 借券成本 / 可借数据；配对、协整、OU | 3 之后评估 |
| 概率与收益预测 | 🟡 方向预测、波动预测（✅）、校准工具、基准 | HMM / GARCH / LightGBM 须胜过基准 | 2 |
| 组合与风险优化 | 🟡 协方差收缩、1% 风险定仓 | 优化器、VaR / CVaR | 3 |
| 自主实验与科学验证 | ✅ 登记表、封存段、试验预算、族内 Holm / 全库 FDR、每月封存段复核 | 失败自动归因 → 新任务（45）；SMC 看板显示试验次数 | 1→2 |

## 3. 重复实现（合并建议）

| 功能 | 位置 | 建议 |
|---|---|---|
| Newey–West | `backtest_utils.newey_west_t`、`simons_evolution/candidate_validation._newey_west_t` | ✅ 已改调 `mre.timeseries`（数字不变） |
| IC | `monthly_ic_data_center.date_ic`、`pro_model.monthly_ic/ic_summary`、`factors.ic_report`、`examples/10_darkpool_test.ic_series` | 新代码用 `mre.ic_series`；旧的 date_ic（最少 40 只）口径保留，结果不变时再替换 |
| Brier | `forecast.brier`、`forecast_review._brier`、`direction_forecast.brier_delta` | 改调 `mre.brier`（一处一个小提交） |
| 滚动分位 | `resonance._pct_rank`、`dix.trailing_percentile`、`free_data.pct_rank_trailing`、`examples/25`、`examples/62`、`scorecard.pctl`、`sentiment_report.pct_rank` | 核对是否“只用过去”后改调 `mre.rolling_percentile`；口径不同（含 / 不含当天）的保留参数 |
| RSI | `indicators.rsi`、`plans.rsi`、`hourly_report.rsi`、`strategies` 内 | 统一到 `indicators.rsi` |
| ATR | `paper_trading.atr14`、`paper_portfolio.atr14`、`examples/45.atr` | 加 `indicators.atr` |
| P/C 写入 | `options_free.merge_pc`（已集中） | ✅ 已由 PR #81 合并 |
| 自助法 | `examples/07_reversal.bootstrap_p`（独立同分布） | 新研究用 `mre.block_bootstrap_ci` |

## 4. 工作流健康（最近一次）

只列 main 上现存的 41 个工作流（PR 分支上的临时验证工作流已删，不计）。**规则问题**：`full-report-direction-validation.yml` 是临时验证工作流，仍留在 main（CLAUDE.md 第 5 条：合并前应删）→ 删除。

| 工作流 | 最近 | 最近时间 | 最近成功 |
|---|---|---|---|
| `alpha-batch.yml` | ⏳ 运行中 | 2026-12-07 |  |
| `aoe-tests.yml` | ✅ | 2026-12-05 | 2026-12-05 |
| `aoe_queue.yml` | ✅ | 2026-12-06 | 2026-12-06 |
| `backtest.yml` | ❌ 失败 | 2026-12-05 | 2026-12-04 |
| `cboe-history.yml` | ✅ | 2026-12-07 | 2026-12-07 |
| `claude.yml` | 跳过 | 2026-12-07 |  |
| `crypto.yml` | ✅ | 2026-12-07 | 2026-12-07 |
| `daily-full-report.yml` | ✅ | 2026-12-05 | 2026-12-05 |
| `daily-volume.yml` | ✅ | 2026-12-05 | 2026-12-05 |
| `darkpool.yml` | ✅ | 2026-12-07 | 2026-12-07 |
| `data-watchdog.yml` | ✅ | 2026-12-06 | 2026-12-06 |
| `discord-test.yml` | ✅ | 2026-12-05 | 2026-12-05 |
| `extra-data.yml` | ✅ | 2026-12-05 | 2026-12-05 |
| `finnhub-check.yml` | ✅ | 2026-12-05 | 2026-12-05 |
| `flow-backfill.yml` | ⏳ 运行中 | 2026-12-07 | 2026-12-06 |
| `free-data.yml` | ✅ | 2026-12-05 | 2026-12-05 |
| `full-report-direction-validation.yml` | 跳过 | 2026-12-05 | 2026-12-05 |
| `fundamentals-macro.yml` | ✅ | 2026-12-06 | 2026-12-06 |
| `ic-monthly.yml` | ✅ | 2026-12-06 | 2026-12-06 |
| `intraday-monitor.yml` | ✅ | 2026-12-04 | 2026-12-04 |
| `kline-patterns.yml` | ✅ | 2026-12-05 | 2026-12-05 |
| `masters.yml` | ✅ | 2026-12-07 | 2026-12-07 |
| `news-sentiment.yml` | ✅ | 2026-12-03 | 2026-12-03 |
| `occ-data.yml` | ✅ | 2026-12-06 | 2026-12-06 |
| `options-feat.yml` | ⏳ 运行中 | 2026-12-07 | 2026-12-06 |
| `options-free.yml` | ✅ | 2026-12-06 | 2026-12-06 |
| `options-hist.yml` | ⏳ 运行中 | 2026-12-07 | 2026-12-06 |
| `paper-trading.yml` | ✅ | 2026-12-06 | 2026-12-06 |
| `paper_scout.yml` | ✅ | 2026-12-06 | 2026-12-06 |
| `price-data.yml` | ✅ | 2026-12-06 | 2026-12-06 |
| `quick-report.yml` | ✅ | 2026-12-06 | 2026-12-06 |
| `research-lab-check.yml` | ⏳ 运行中 | 2026-12-07 | 2026-12-07 |
| `see-tests.yml` | ✅ | 2026-12-07 | 2026-12-07 |
| `see_daily.yml` | 从未运行 |  |  |
| `see_knowledge.yml` | ✅ | 2026-12-05 | 2026-12-05 |
| `see_monthly.yml` | ❌ 失败 | 2026-12-06 |  |
| `see_weekly.yml` | 从未运行 |  |  |
| `ssd_quality.yml` | ✅ | 2026-12-05 | 2026-12-05 |
| `unusual-options.yml` | ✅ | 2026-12-05 | 2026-12-05 |
| `w3-panel.yml` | ✅ | 2026-12-07 | 2026-12-07 |
| `w3-reverse.yml` | ✅ | 2026-12-06 | 2026-12-06 |
| `pages-build-deployment` | ✅ | 2026-12-07 | 2026-12-07 |

需要处理：`backtest.yml`（最近失败）→ Codex。`see_monthly.yml` 失败原因是脚本找不到 `simons_evolution` 包（缺 sys.path）→ Claude 已在 AQMRE 自动升级 PR 修复。`see_daily.yml`、`see_weekly.yml` 是 12-06 晚才加的，定时还没到，不是故障。`full-report-direction-validation.yml` 已删。

## 5. 全部代码清单（quant_lab / scripts / examples / simons_evolution / ssd / aoe）

“被引用”= 其他文件里出现该模块名的次数；“工作流”= 被 `.github/workflows` 直接调用。两者都为 0 的是一次性研究脚本（结论已写在 backtests/ 或 shared/），不删，但新研究不要复制它们的统计代码。

| 文件 | 行数 | 被引用 | 工作流 | 说明 |
|---|---|---|---|---|
| `aoe/budget.py` | 25 | 9 |  | Per-run API budget. External model-provider calls remain disabled at $ |
| `aoe/issue_queue.py` | 164 | 2 |  | Durable GitHub Issues queue with deduplication, request budgets and re |
| `aoe/registry.py` | 29 | 12 |  | Load the shared Research Lab registry and AOE capability extension. |
| `aoe/results.py` | 94 | 39 |  | Experiment result collection using the PR #47 validator and registries |
| `aoe/router.py` | 21 | 2 |  | Capability-based routing to a repository queue; never calls an AI dire |
| `aoe/task_schema.py` | 87 | 3 |  | Task validation and stable idempotency keys for the AOE issue queue. |
| `examples/01_rsi_backtest.py` | 36 | 0 |  | 示例 1：复现并修正 Megapro 的 RSI 低买高卖回测。 |
| `examples/02_multifactor.py` | 46 | 0 |  | 示例 2：多因子选股。计算因子 → IC 检验 → 等权合成 → 每月选前 5 只。 |
| `examples/03_moon_event_study.py` | 27 | 0 |  | 示例 3：用正确的事件研究方法，重新检验"月相影响股价"。 |
| `examples/04_tmg_6a_model.py` | 71 | 0 |  | 示例 4：建立 TMG + 技术面的"6A 简化版"模型，并回测。 |
| `examples/05_six_a_model.py` | 101 | 0 |  | 示例 5：完整 6A 模型。 |
| `examples/06_institutional_model.py` | 177 | 0 |  | 示例 6：机构式多因子模型，S&P 500 股票池。 |
| `examples/07_reversal.py` | 134 | 0 |  | 大盘反转检验：现在的反弹是不是真正见底？ |
| `examples/08_flow_signals.py` | 89 | 0 |  | 主力资金流入 / 流出信号：先检验哪些信号历史上有用，再看今天哪些股票触发了。 |
| `examples/09_level_test.py` | 46 | 0 |  | 阻力位 / 支撑位有效性检验（S&P 500 成分股，2016 至今）。 |
| `examples/10_darkpool_test.py` | 135 | 2 |  | 暗池信号检验：FINRA 每日场外卖空占比，到底能不能预测涨跌？ |
| `examples/11_gamma_test.py` | 194 | 0 |  | Gamma / 期权墙检验：用真实历史期权链（philippdubach/options-data，免费，2008–2025）。 |
| `examples/12_factor_lab.py` | 142 | 0 |  | TA / MA / SA 因子实验室：挑出真正有用的，换掉没用的，再比较新旧模型。 |
| `examples/13_vcp_test.py` | 132 | 0 |  | VCP（波动收缩形态，Minervini）突破检验：S&P 500 成分股，2016 至今。 |
| `examples/14_ml_model.py` | 117 | 0 |  | 我们自己的机器学习模型 v1：LightGBM 前进式训练（每年重训一次，永不偷看未来）。 |
| `examples/15_ml_v2.py` | 195 | 4 |  | 自己的 ML 模型 v2：只用免费数据，比 v1 多三类信息 + 更长历史。 |
| `examples/16_vix_bottom.py` | 31 | 0 |  | VIX 抄底信号检验：SPY 2007 起，信号后 20/60/120 日收益 vs 任意一天（自助法 p 值，事件去重 20 交易日）。 |
| `examples/18_honest_eval.py` | 213 | 25 |  | 诚实评估（升级到专业做法的第一步）：看清 ML v2 剥掉偏差之后还剩多少真实选股能力。 |
| `examples/19_fundamental_factors.py` | 129 | 7 |  | 财报因子检验（M3）：SEC companyfacts 点时数据 + 历史成分股，按 18_honest_eval 的严格标准检验。 |
| `examples/20_ml_v3.py` | 232 | 1 |  | ML v3（M2）：按专业做法重建训练流程，并用 M1 的严格标准评估。 |
| `examples/21_mag7_signals.py` | 143 | 0 |  | 七大科技股专项信号检验：逐笔主力资金（data/flow）+ 期权特征（data/options_feat）+ 新闻情绪。 |
| `examples/22_calibration.py` | 60 | 0 |  | 模型分数 → 看多 / 看跌概率（校准）：用 ML v3 的历史分数（backtests/results/ml_v3_scores.csv. |
| `examples/23_legends.py` | 168 | 0 |  | 传奇投资人方法检验（用我们自己的数据和严格口径）： |
| `examples/24_setups.py` | 186 | 0 |  | Martin Luk 三种形态回测：胜率、盈亏比、期望值，按市场环境拆开看（多模型系统的第一块）。 |
| `examples/25_fear_composite.py` | 115 | 0 |  | 恐慌综合指数（大盘择时）：把几个各自偏弱的恐慌信号合成一个，用 1993 年以来的长历史检验。 |
| `examples/26_liquidity_trend.py` | 90 | 0 |  | 德鲁肯米勒式大盘择时：流动性（美联储净流动性方向）＋ 趋势（SPY vs 200 日线）。 |
| `examples/27_rotation.py` | 109 | 0 |  | 方向层两个经典模型（月频，每月最后一个交易日调仓，下个月持有）： |
| `examples/28_tops_bottoms.py` | 144 | 0 |  | 见底与逃顶信号检验（SPY，2000 年起）。 |
| `examples/29_allocation_fair.py` | 110 | 0 |  | 仓位规则的公平复测：收盘出信号、次日开盘执行，按成交额扣单边 0.10%，空仓拿国债； |
| `examples/30_fair_stock_and_exits.py` | 190 | 2 |  | 两个公平检验： |
| `examples/31_smallmid_setups.py` | 126 | 0 |  | 形态在"对口"股票池里的检验：全美普通股（NYSE/NASDAQ/AMEX），每天只保留 股价 ≥ 5 美元、 |
| `examples/32_long_horizon.py` | 113 | 1 |  | 长周期经典因子（持有 3 / 6 / 12 个月）的公平检验： |
| `examples/33_long_horizon_2010.py` | 7 | 0 |  | #53 的加长版：起点从 2013 提前到 2010（SEC XBRL 能覆盖的最早时期），其余规则与 32_long_horizon 完全 |
| `examples/34_etf_risk_warning.py` | 122 | 1 |  | 学习 W3Data/Megapro 公开说明里的一条规则（我们自己的实现，不是对方代码）： |
| `examples/35_buffett_fear.py` | 172 | 1 |  | 学习 W3Data MegaFG 的理念（巴菲特：别人恐惧时贪婪），用我们自己的、公开的算法检验： |
| `examples/36_muse_ideas.py` | 278 | 0 |  | Muse 登记的想法（按 shared/待检验.md 文末专节的精确规则）： |
| `examples/37_p0_forecast.py` | 175 | 0 |  | Alpaca SIP direction forecasts and a frozen chronological holdout. |
| `examples/38_cot_test.py` | 70 | 1 |  | #61 CFTC 期货持仓能否预测大盘？（统一检验标准 v2） |
| `examples/39_resonance_test.py` | 154 | 0 |  | 按已登记的共振计数检验 SPY 后续收益与回撤。 |
| `examples/40_insider_13f.py` | 132 | 0 |  | SEC Form 4 / 13F point-in-time event study with Alpaca SIP returns. |
| `examples/41_tsla_w3data.py` | 135 | 0 |  | #62 用特斯拉多年数据验证 W3Data 式指标（用户要求：“拿特斯拉多年数据去回测”）。 |
| `examples/43_breadth_market.py` | 154 | 4 |  | #63 市场广度用来判断大盘阶段（用户：“广度是检测大盘”）。 |
| `examples/44_model_arena.py` | 160 | 0 |  | Compare four long-horizon stock-selection and five breakout research m |
| `examples/45_luk_vcp_native.py` | 183 | 0 |  | Point-in-time Luk/VCP event study with native risk exits and matched r |
| `examples/46_full_report_calibration.py` | 169 | 0 |  | Calibrate full-report combinations on Alpaca SIP and dated S&P 500 mem |
| `examples/47_flow_reversal.py` | 136 | 0 |  | Preregistered Alpaca SIP flow reversal study. Full run waits for cover |
| `examples/48_finnhub_revisions.py` | 106 | 0 |  | Monthly Finnhub recommendation and upcoming-quarter EPS revision resea |
| `examples/49_ta_research.py` | 302 | 0 |  | Alpaca technical study T5–T10 and confirmation E1/E2/E5/E7. |
| `examples/50_simons_ic.py` | 85 | 1 |  | 西蒙斯模型训练第一步：用 data/kline 补出历史信号，算每个信号的预测力（IC = 信号排名与未来 20 日超额收益排名的相关）。 |
| `examples/51_simons_ic_monthly.py` | 200 | 2 |  | 西蒙斯模型训练第 3 次：按学术口径重测价格 / 成交量信号的 IC（💭 研究，不改正式评分）。 |
| `examples/52_fear_greed_study.py` | 316 | 1 |  | F0 daily v3 history, F4 stock distress and F5 market confirmations. |
| `examples/60_human_rules.py` | 47 | 0 |  | 恐慌 / 追涨 / 确认条件快速事件检验（Alpaca 日线 data/kline；VIX 来自 FRED，t 日收盘可得）。 |
| `examples/62_pc_vix_study.py` | 293 | 0 |  | 预注册的 P/C 与 VIX 家族信号检验；所有新信号均为观察项、0 票。 |
| `examples/fear_greed_cboe_history.py` | 136 | 0 |  | Fill the F5d market-total Put/Call input from dated official Cboe dail |
| `examples/model_consolidation.py` | 391 | 0 |  | Compare archived model outputs and causally replay their price-observa |
| `examples/monthly_ic_data_center.py` | 274 | 2 | 是 | Monthly walk-forward IC weights using the versioned data-center panel. |
| `examples/w3data_breadth_study.py` | 130 | 0 |  | W3Data 广度振荡器的独立 SPY 方向预测实验。 |
| `quant_lab/allocation.py` | 76 | 4 |  | 总仓位判断（纸面跟踪中，未升级实盘）：给出"进攻 / 中性 / 防守"和股票仓位上限。 |
| `quant_lab/alpaca_data.py` | 278 | 37 |  | Alpaca 市场数据接入（全市场合并行情 SIP，2016 年起）。 |
| `quant_lab/alpaca_options.py` | 304 | 4 |  | Alpaca 期权历史（2024-02 起，默认行情按账户权限）→ 每只标的的每日派生指标。 |
| `quant_lab/alpha158.py` | 130 | 1 |  | Qlib Alpha158 特征（按 Qlib 公开的表达式用 numpy 重写，不依赖 qlib 包）。 |
| `quant_lab/auto_expand.py` | 34 | 3 |  | 数据中心自动扩充（用户 2026-12-06：“自动增加”）：每次运行在原名单之外，按成交额从高到低再加 N 只还没有数据的股票。 |
| `quant_lab/backtest.py` | 100 | 5 | 是 | 向量化回测引擎。 |
| `quant_lab/backtest_utils.py` | 57 | 23 |  | 回测公用工具（统一回测标准，2026-12-03 按 ChatGPT 代码审查新增）。 |
| `quant_lab/breadth_divergence.py` | 54 | 1 |  | Compare breadth at a fresh SPY extreme with its prior comparable extre |
| `quant_lab/candidate_factors.py` | 111 | 4 |  | TA / MA / SA 候选因子（只用免费数据）。约定：先按"本意"定义方向，是否有效、方向对不对，交给检验。 |
| `quant_lab/data.py` | 54 | 136 | 是 | 数据加载：优先用 yfinance 在线下载，也支持读取本地 CSV。 |
| `quant_lab/direction_forecast.py` | 123 | 1 |  | Date-aligned direction labels, baselines, and chronological evaluation |
| `quant_lab/dix.py` | 58 | 8 |  | FINRA off-exchange short-sale ratio proxy, with point-in-time constitu |
| `quant_lab/dp_position.py` | 42 | 2 |  | 暗池仓位（Stockgrid / OpenBB 口径）+ W3Data 式暗池方向，全部由 FINRA 每日场外卖空量算出（用户 2026- |
| `quant_lab/economic_calendar.py` | 137 | 1 |  | Upcoming US policy and economic releases from official calendars. |
| `quant_lab/event_labels.py` | 99 | 0 |  | Barrier labels and purged walk-forward meta-labels for research signal |
| `quant_lab/event_study.py` | 96 | 1 |  | 事件研究（对应 6A 里的 EA）。 |
| `quant_lab/extra_factors.py` | 81 | 2 |  | 价格以外的候选因子：暗池（FINRA 场外卖空，2010 起）和 SEC 基本面（按申报日）。 |
| `quant_lab/factors.py` | 111 | 12 |  | 多因子模型：计算因子 → 检验预测力（IC）→ 标准化 → 合成总分。 |
| `quant_lab/fama_french.py` | 105 | 1 |  | Fama-French 因子归因（机构评估业绩的标准做法）。 |
| `quant_lab/fear_greed.py` | 122 | 20 |  | Fear and greed v3 observations, with v2 preserved for comparison. |
| `quant_lab/fear_greed_study.py` | 159 | 1 |  | Point-in-time inputs and frozen comparisons for the fear/greed study. |
| `quant_lab/finnhub.py` | 175 | 6 |  | Finnhub company events and derived analyst observations. |
| `quant_lab/flow_signals.py` | 94 | 1 | 是 | 主力资金流入 / 流出信号。 |
| `quant_lab/forecast.py` | 145 | 11 | 是 | 大盘预测模型：给出“概率”而不是口头判断，并且公开它的历史成绩。 |
| `quant_lab/free_data.py` | 217 | 10 |  | 免费官方数据源（都不需要密钥）： |
| `quant_lab/full_report_calibration.py` | 104 | 3 |  | Shared full-report scoring and held-out historical scenario statistics |
| `quant_lab/fundamentals_pit.py` | 281 | 9 |  | 点时（point-in-time）财报因子：从 SEC companyfacts（XBRL）算，每个数字只在它的"申报日"之后才可用。 |
| `quant_lab/indicators.py` | 31 | 10 |  | 常用技术指标。所有函数只使用当前及以前的数据，不会偷看未来。 |
| `quant_lab/insider_13f.py` | 109 | 1 |  | Point-in-time signals from SEC Form 4 and 13F bulk archives. |
| `quant_lab/level_test.py` | 146 | 1 |  | 检验"阻力位 / 支撑位"是否真的有效。 |
| `quant_lab/levels.py` | 151 | 13 | 是 | 机构阻力位 / 支撑位：把几类"大资金会在意的价位"放在一起，找重合的地方。 |
| `quant_lab/master_screens.py` | 83 | 1 |  | 三位选股大师的规则（2026-12-06 用户：“选三个好的大师来选股”“好股票要在底部建仓”“你不需要判断，提供各种信号”）。 |
| `quant_lab/model_arena.py` | 162 | 1 |  | Point-in-time comparisons for independent stock-selection research mod |
| `quant_lab/mre/baselines.py` | 129 | 2 |  | 简单基准模型（AQMRE 门 1，2026-12-07）。复杂模型（HMM、LightGBM…）在验证期必须同时胜过这里的 |
| `quant_lab/mre/cross_section.py` | 107 | 2 |  | 横截面因子统计（MRE，任务 42）。输入都是宽表：行 = 日期，列 = 股票。 |
| `quant_lab/mre/multitest.py` | 49 | 2 |  | 多重检验校正（同时测很多个信号时，防止“碰巧显著”）。 |
| `quant_lab/mre/probability.py` | 92 | 7 |  | 概率预测评估与校准（MRE，任务 42）。y ∈ {0,1}，p ∈ [0,1]。 |
| `quant_lab/mre/risk.py` | 29 | 14 |  | 协方差收缩（MRE，任务 42）。 |
| `quant_lab/mre/timeseries.py` | 112 | 7 |  | 时间序列统计（MRE，任务 42）。 |
| `quant_lab/news_features.py` | 52 | 5 |  | 新闻情绪特征（读 data/news_sent/*.csv.gz，由 scripts/news_sentiment_backfill.py  |
| `quant_lab/notify.py` | 51 | 5 |  | 信号推送（对应 Megapro 的 Discord-Bots）。 |
| `quant_lab/overfit.py` | 89 | 3 |  | 防过度拟合工具（López de Prado《Advances in Financial Machine Learning》、Bailey  |
| `quant_lab/plans.py` | 105 | 1 |  | 交易操作系统：把“分析”变成“可执行的计划 + 每日技术信号”。 |
| `quant_lab/popular.py` | 143 | 10 | 是 | 自建"热度榜"：仿照 W3Data / Megapro 的 Most Popular Stocks，全部用免费数据。 |
| `quant_lab/pro_model.py` | 679 | 55 |  | 机构式多因子股票模型。 |
| `quant_lab/regime.py` | 31 | 7 |  | 市场环境识别：给每个交易日贴标签，供多模型系统按环境挑模型。 |
| `quant_lab/report_evidence.py` | 389 | 2 |  | Point-in-time data and display helpers for the five-dimension report. |
| `quant_lab/research_lab.py` | 173 | 3 | 是 | Contracts for the repository's shared, non-production research lab. |
| `quant_lab/research_protocol.py` | 317 | 2 |  | 统一研究协议（SQRC V2.0 任务 41）：封存数据段 + 测试登记表 + 多重检验门槛。 |
| `quant_lab/resonance.py` | 74 | 7 |  | 多信号共振：把几个"互相独立、事先登记"的大盘信号按天对齐，数一数同时亮了几个。 |
| `quant_lab/reversal.py` | 151 | 8 |  | 大盘反转（见底）检验：把常见的"见底信号"写成可计算的规则，并用历史数据检验。 |
| `quant_lab/sbi.py` | 164 | 4 |  | 幸运模型（Simons Bullish-Bearish Index）：把大盘指标都翻成同一套 7 档评级，再合成总评。 |
| `quant_lab/scanners.py` | 218 | 12 | 是 | 每日扫描器：Gamma Squeeze 突破 + Martin Luk 买入信号。只发信号给自己，不自动下单。 |
| `quant_lab/sec_edgar.py` | 258 | 9 |  | SEC EDGAR 资金流数据（对应 6A 里的 MA）：Form 4 内部人交易、13F 机构持仓。 |
| `quant_lab/sec_smart_money.py` | 152 | 3 |  | SEC EDGAR 聪明钱（免费，需 SEC_USER_AGENT = "姓名 邮箱"）： |
| `quant_lab/sector_rotation.py` | 25 | 2 |  | Shared sector inputs and the rotation experiment's 3/6/12-month moment |
| `quant_lab/signals.py` | 75 | 39 | 是 | 统一信号格式（见 shared/统一训练方案.md 第五节）：data/signals/{模型名}.csv |
| `quant_lab/sip_sessions.py` | 41 | 7 |  | Regular trading sessions for complete-day Alpaca SIP reports. |
| `quant_lab/six_a.py` | 249 | 1 |  | 完整 6A 模型。 |
| `quant_lab/sixa.py` | 172 | 8 |  | 6A V2 data contract and evidence gate. No indicators are trained here. |
| `quant_lab/strategies.py` | 33 | 1 |  | 策略：输入价格数据，输出每天收盘后的目标仓位（0~1）。 |
| `quant_lab/ta_research.py` | 289 | 1 |  | Causal signal events and execution for the preregistered technical stu |
| `quant_lab/thetadata.py` | 174 | 2 |  | ThetaData（v3 Theta Terminal 本地 REST，默认 http://127.0.0.1:25503/v3）客户端 + |
| `quant_lab/tmg.py` | 93 | 3 |  | TMG 模型（主题 Theme + 护城河 Moat + 成长 Growth），参考 Megapro 官网的 TMG 投资法。 |
| `quant_lab/unified_model/discipline.py` | 39 | 1 |  | Exit priority, stop-risk sizing and the market cap on new entries. |
| `quant_lab/unified_model/gate.py` | 83 | 12 |  | Market gate for new entries and total portfolio exposure. |
| `quant_lab/unified_model/scoring.py` | 64 | 4 |  | Official SQM scoring weights, restricted to validated and implemented  |
| `quant_lab/volume_monitor.py` | 99 | 1 |  | 每日成交量监控：找出成交量明显异常的股票。 |
| `quant_lab/wall_study.py` | 121 | 0 |  | Pre-registered, point-in-time event construction for OCC call/put wall |
| `scripts/alpaca_plan.py` | 37 | 1 | 是 | 自动识别 Alpaca 行情订阅档位（用户 2026-12-06：“自动升级”）。 |
| `scripts/alpha_batch.py` | 138 | 0 | 是 | AQMRE 任务 43：候选因子批量检验（日频、统一口径、自动登记）。 |
| `scripts/aoe.py` | 75 | 4 | 是 | AOE CLI: route research tasks to the GitHub queue and validate results |
| `scripts/block_trades_report.py` | 171 | 0 | 是 | 大宗交易日报：七大科技股的股票大宗成交（Alpaca 逐笔）+ 科技股异常期权成交（雅虎期权链，免费近似）。 |
| `scripts/build_darkpool.py` | 294 | 2 | 是 | 暗池数据中心：两份数据，都只存派生汇总，随 Release `data-prices` 发布。 |
| `scripts/build_fundamentals.py` | 93 | 1 | 是 | 数据中心：全部股票的点时（PIT）基本面，按 SEC **申报日**入库（用户 2026-12-05：先做基本面和宏观长历史）。 |
| `scripts/build_macro_long.py` | 53 | 0 | 是 | 数据中心：宏观长历史（FRED，2005 年起，免费、不需要密钥）→ data/macro/fred_long.csv（用户 2026-12 |
| `scripts/build_repo_tables.py` | 94 | 0 | 是 | Build shared derived-data Parquet tables and the source-tagged options |
| `scripts/build_stock_data.py` | 142 | 1 | 是 | 数据中心：给面板里的**全部股票**生成逐日的派生数据，和行情一起发布到 Release data-prices（用户 2026-12-05 |
| `scripts/cboe_history.py` | 37 | 0 | 是 | Compatibility CLI: Cboe P/C persistence is delegated to options_free ( |
| `scripts/consensus.py` | 47 | 2 | 是 | 每日模型共识 → shared/模型共识.md（统一训练方案第六节，第 1 阶段：投票）。不构成投资建议。 |
| `scripts/cot_report.py` | 36 | 0 | 是 | CFTC 期货持仓周报：E-mini 标普 / 纳指的资管、杠杆基金、交易商净持仓 → shared/期货持仓.md |
| `scripts/crypto_data.py` | 202 | 0 | 是 | 加密货币数据中心（用户 2026-12-07：“做”）。在 GitHub Actions 上跑，每天全量重取（请求很少）。 |
| `scripts/crypto_report.py` | 73 | 0 | 是 | BTC / ETH 日 K（Alpaca 加密货币行情，免费无需授权）+ 技术指标 + 加密恐惧贪婪（alternative.me 公开接口 |
| `scripts/daily_full_report.py` | 54 | 0 | 是 | Generate full reports for the watchlist after a completed NYSE session |
| `scripts/daily_volume.py` | 88 | 0 | 是 | 每日成交量监控脚本。GitHub Actions 每个交易日收盘后自动运行，也可以手动运行： |
| `scripts/darkpool_levels.py` | 70 | 2 | 是 | 暗池大单价位：用主力资金数据（data/flow，Alpaca 逐笔派生）里每天的场外大宗金额和大宗均价， |
| `scripts/data_watchdog.py` | 147 | 0 | 是 | 数据库看门狗：每天早上检查每份数据是不是最新、对应工作流上一轮有没有失败； |
| `scripts/discord_popular.py` | 28 | 0 | 是 | 把热门榜（reports/popular/最新.md）前 15 名推到 Discord（DISCORD_WEBHOOK_URL），只发文字。 |
| `scripts/discord_test.py` | 17 | 0 | 是 | 向 DISCORD_WEBHOOK_URL 发一条测试消息（不打印网址）。 |
| `scripts/discord_unusual.py` | 37 | 0 | 是 | 把最新异常期权汇总推到 Discord（DISCORD_WEBHOOK_URL），只发文字不附文件。不打印网址。不构成投资建议。 |
| `scripts/dix_check.py` | 42 | 1 | 是 | 用 SqueezeMetrics 免费 DIX 历史核对我们自己算的 DIX（data/dix/history.csv）。 |
| `scripts/dix_report.py` | 76 | 0 | 是 | Update the 6A MA DIX observation using FINRA's CNMS daily files. |
| `scripts/dp_position_build.py` | 47 | 0 | 是 | 暗池仓位（Stockgrid 口径）全市场计算，接在暗池数据中心（build_darkpool.py）之后——用户 2026-12-06：“ |
| `scripts/dpm_quality.py` | 229 | 0 |  | Read-only quality audit for the FINRA Reg SHO off-exchange short-volum |
| `scripts/extra_data.py` | 238 | 1 | 是 | 补充数据（2026-12-05 用户：接通）：做空比例、Cboe 全市场 Put/Call、融资余额、美元指数与 10 年美债，外加每日新闻 |
| `scripts/fear_greed_report.py` | 118 | 0 | 是 | 每日巴菲特式恐惧贪婪（v3，quant_lab/fear_greed.py）：标普 500 + 关注股 + 大盘 ETF。 |
| `scripts/fetch_price_cache.py` | 169 | 1 | 是 | 下载「行情数据中心」生成的日线面板，给没有密钥的环境离线训练、回测用。 |
| `scripts/finnhub_check.py` | 23 | 0 | 是 | 检查 FINNHUB_API_KEY 是否已在 GitHub Secrets 里接通（不打印 key）。 |
| `scripts/flow_backfill.py` | 162 | 5 | 是 | 逐笔主力资金回补（M4 简化版）：七大科技股，每天一行汇总，存 data/flow/<代码>.csv。 |
| `scripts/full_report.py` | 888 | 6 | 是 | 完整分析报告（模型自动出）：技术（详细）+ 主力资金（详细）+ 情绪 + 大盘 + 基本面/事件 + 情景与交易计划。 |
| `scripts/hot_lists.py` | 331 | 0 | 是 | 热门 ETF 榜 + 十倍股榜（仿 W3Data 的 Top ETFs Today / Tenbagger Stocks），每个交易日收盘后 |
| `scripts/hourly_report.py` | 180 | 0 |  | 小时级技术分析（盘中用）。 |
| `scripts/intraday_monitor.py` | 174 | 0 | 是 | 盘中监测：大盘指数、恐慌指数、共享价位（shared/监测价位.csv）、自选股大幅波动。 |
| `scripts/kline_patterns.py` | 291 | 2 | 是 | K 线（蜡烛图）导出 + 形态识别 + 历史统计。 |
| `scripts/level_alerts.py` | 75 | 0 | 是 | 读 shared/监测价位.csv，检查最新收盘是否突破 / 跌破，写 shared/提醒.md，并可推送 Discord。 |
| `scripts/levels_report.py` | 211 | 1 | 是 | 机构阻力位 / 支撑位 + 各价位资金流向。 |
| `scripts/macro_report.py` | 166 | 1 | 是 | 方向层 + 环境层的免费官方数据日报 → shared/宏观环境.md；暗池每周汇总 → data/darkpool/{代码}.csv。 |
| `scripts/main_force_report.py` | 230 | 2 | 是 | 主力资金建仓区（Alpaca 全市场逐笔）。 |
| `scripts/market_forecast.py` | 159 | 1 | 是 | 大盘预测（SPY）：每天收盘后给出未来 20 个交易日的概率预测，并附上模型的历史样本外成绩。 |
| `scripts/market_scorecard.py` | 143 | 0 | 是 | 大盘评分卡（每日）→ shared/大盘评分.md：按具体指标逐项判断"见底 / 见顶 / 中性"，给出明确结论和关键价位。 |
| `scripts/master_backtest.py` | 205 | 0 | 是 | 三位选股大师统一回测 + 今日候选（在 GitHub 上跑：.github/workflows/masters.yml）。 |
| `scripts/model_scorecard.py` | 111 | 2 | 是 | 模型成绩单（实盘纸面跟踪，模型“自己学”）：把 data/signals/ 里每个模型发过的信号，按真实后续行情自动打分。 |
| `scripts/news_sentiment_backfill.py` | 106 | 1 | 是 | 新闻情绪回补（FinBERT）：Alpaca/Benzinga 新闻 → 逐条打分 → 按（日期，股票）汇总，存 data/news_sen |
| `scripts/occ_data.py` | 144 | 0 | 是 | OCC（美国期权清算公司）免费批量数据（用户 2026-12-06：“接通 OCC”）。在 GitHub Actions 上跑（本地沙箱连不 |
| `scripts/options_daily.py` | 57 | 4 | 是 | 期权数据积累（Muse 任务单，用户 2026-12-03 批准）：每个交易日收盘后，用免费源采集核心池期权衍生量， |
| `scripts/options_feat_backfill.py` | 93 | 0 | 是 | 期权特征回补（ThetaData 免费档日终数据）：七大科技股 + SPY/QQQ，每周最后一个交易日一行，存 data/options_f |
| `scripts/options_free.py` | 322 | 3 | 是 | 免费期权 / 波动率数据（用户 2026-12-06：“期权数据太少”“全部做”）。在 GitHub Actions 上跑（本地沙箱连不上  |
| `scripts/options_full.py` | 50 | 4 | 是 | 期权全量口径（用户 2026-12-06：个股仪表盘第 1 项要和 W3Data 对得上——“数据第一”）。 |
| `scripts/options_hist.py` | 110 | 14 | 是 | 用 Alpaca 免费档（2024-02 起）补齐 / 增量更新期权派生指标 → data/options_hist/<代码>.csv |
| `scripts/options_sources.py` | 228 | 1 |  | Normalize the four existing option-summary feeds and compare overlappi |
| `scripts/paper_portfolio.py` | 299 | 0 | 是 | 模型纸面组合（只是模拟，不下单）。 |
| `scripts/paper_scout.py` | 148 | 0 | 是 | 论文自动学习（每周）：从 arXiv 量化金融板块抓最近的新论文，挑出和本系统相关的，写成待检验清单。 |
| `scripts/paper_trading.py` | 468 | 0 | 是 | Alpaca 模拟账户 · 短 / 中 / 长三线自动操作（设计见 shared/设计/Alpaca模拟账户-三线操作系统-V1.0.md） |
| `scripts/plan_monitor.py` | 86 | 0 | 是 | 交易操作台：读 shared/交易计划.csv，按收盘数据给每条计划出技术信号 → shared/操作台.md + data/signals |
| `scripts/popular_stocks.py` | 154 | 0 | 是 | 自建热度榜（仿 W3Data Most Popular Stocks）。 |
| `scripts/prefetch_prices.py` | 137 | 0 | 是 | 预取价格面板到本地缓存，供无网环境（如 Codex 云端的 agent 阶段）离线训练。 |
| `scripts/research_lab.py` | 70 | 2 | 是 | Validate shared research-lab registries and render the Agent research  |
| `scripts/resonance_board.py` | 1269 | 7 | 是 | 共振榜：技术 7 个指标共振 + 资金 + 情绪，像 W3Data 热门股那样一张表扫完全部股票。 |
| `scripts/sbi_charts.py` | 123 | 0 | 是 | 幸运模型详细图（W3Data 页面样式）：每项一张——上面近一年 SPY 价格（背景颜色 = 该指标当天的 7 档评级）， |
| `scripts/sbi_dashboard.py` | 147 | 0 | 是 | 幸运模型 · 大盘恐惧贪婪图 + 个股仪表盘（用户 2026-12-06：“我们也设立这个在幸运模型”“添加进入模型”）。 |
| `scripts/sbi_report.py` | 141 | 1 | 是 | 幸运模型：每日生成 10 个仪表盘 + 总评的 7 档评级、仪表图、每档历史回测。 |
| `scripts/scanners.py` | 261 | 11 | 是 | 每日扫描：Gamma Squeeze 突破 + Martin Luk 买入信号 + VCP 突破 → shared/扫描信号.md、repo |
| `scripts/scorecard.py` | 157 | 2 | 是 | 每日评分卡（仿 W3Data）：七大科技股 + 自选股，每只一行。 |
| `scripts/see_apply_weights.py` | 26 | 0 | 是 | Apply a state-machine-approved scoring-weight transition; no trading a |
| `scripts/see_daily.py` | 50 | 0 | 是 | Run the SEE prediction-review loop without training or changing the mo |
| `scripts/see_monthly_upgrade.py` | 106 | 0 | 是 | Report the monthly, fail-closed SEE model-upgrade decision. |
| `scripts/see_weekly.py` | 61 | 0 | 是 | SEE 周报：把 AOE 队列里还没处理的 Issue 汇总成一页，附一段可以直接粘贴给 Codex 的指令。 |
| `scripts/sentiment_report.py` | 129 | 1 | 是 | 个股情绪分析（期权市场 + 大盘恐慌指数）。 |
| `scripts/signal_review.py` | 70 | 0 | 是 | 纸面交易复盘：把扫描器发过的每个信号（data/scanner/*.csv）按同样规则自动跟踪到底， |
| `scripts/sixa_overview.py` | 104 | 1 |  | Render the existing 6A V2 snapshot as a compact mobile-readable Markdo |
| `scripts/sixa_report.py` | 525 | 1 | 是 | 6A 多空清单：每只股票按 FA 基本面 / TA 技术 / MA 资金 / SA 情绪 / PA 宏观政策 / EA 事件 列出偏多和偏空 |
| `scripts/sixa_v2.py` | 330 | 1 | 是 | Publish the shared 6A snapshot; legacy reports are rendered from the s |
| `scripts/skle.py` | 62 | 0 | 是 | Command line for authorized local knowledge ingestion and research tas |
| `scripts/smart_money.py` | 92 | 0 | 是 | 聪明钱报告 → shared/聪明钱.md：知名基金 13F 季度变动 + 七大科技股内部人 Form 4 公开市场买卖。 |
| `scripts/split_flow_signals.py` | 98 | 0 | 是 | 拆单监控（用户 2026-12-06：“主力资金有些分开买入，也要注意”）。 |
| `scripts/ssd_cli.py` | 44 | 0 | 是 | Inspect the shared SSD catalog and run a read-only integrity audit. |
| `scripts/stock_dashboard.py` | 373 | 1 | 是 | SQRC Stock Dashboard：按 W3Data 个股仪表盘的样式画（用户 2026-12-06：“根据里面的，创造与他一样的图型 |
| `scripts/stock_report.py` | 104 | 0 | 是 | 个股体检：用机构式模型的同一套因子，看一只股票在同行业里处于什么位置。 |
| `scripts/tech_report.py` | 234 | 6 | 是 | 个股技术分析：均线、RSI、MACD、布林带、ATR、成交量、支撑压力、斐波那契，并画图。 |
| `scripts/unusual_options.py` | 89 | 0 | 是 | 每日异常期权扫描（Alpaca 免费档，收盘后）：成交量 ≥1000 张、≥3 倍前一日未平仓量（或原来没有仓位）、成交额 ≥50 万美元。 |
| `scripts/volume_report.py` | 301 | 3 | 是 | 个股成交量分析。 |
| `scripts/w3_panel.py` | 206 | 2 | 是 | W3Data 风格个股面板（用户 2026-12-05 看了 W3Data 的 TSLA 页面后要求）：每只重点关注股 6 张图。 |
| `scripts/w3_panels.py` | 188 | 2 |  | W3Data 式六宫格面板（用户 2026-12-06：“报告必出这个给我”）。全部用我们自己的数据画，不抓 W3Data 网站。 |
| `scripts/w3_reverse.py` | 75 | 0 | 是 | 反推 W3Data 个股仪表盘期权三格的算法（用户 2026-12-06：“图片我已经给你”）。 |
| `scripts/w3data_signals.py` | 197 | 0 | 是 | W3Data 三项信号的每日读数（Codex PR #5/#6/#7 的研究口径），写 data/w3data/latest.json 供  |
| `scripts/weekly_report.py` | 111 | 0 |  | 周线技术分析：python scripts/weekly_report.py TSLA |
| `simons_evolution/auto_upgrade.py` | 237 | 3 |  | Fail-closed monthly Champion/Challenger gates for SEE. |
| `simons_evolution/candidate_validation.py` | 263 | 0 |  | Deterministic, provenance-tracked validation for SEE research candidat |
| `simons_evolution/error_learning.py` | 261 | 2 | 是 | Exploratory, maturity-gated forecast error segmentation for SEE. |
| `simons_evolution/forecast_review.py` | 136 | 2 | 是 | Maturity-gated evaluation of the repository's existing SPY OOS forecas |
| `simons_evolution/paper_competition.py` | 65 | 1 |  | Paired, same-date paper comparison of the official SQM and research ch |
| `simons_evolution/task_queue.py` | 64 | 1 | 是 | Bridge SEE diagnostics into the shared AOE research queue. |
| `simons_evolution/upgrade_lifecycle.py` | 202 | 1 |  | Persistent, fail-closed automatic trial, promotion-ready, and rollback |
| `simons_evolution/weight_registry.py` | 132 | 1 |  | Versioned application of approved score weights; never changes trading |
| `ssd/data_access.py` | 103 | 3 |  | Read-only facade over the repository's existing canonical ``data/`` st |
| `ssd/quality.py` | 80 | 6 |  | Non-mutating validation for SSD metadata and per-symbol daily OHLCV fi |

## 6. 缺口 → 任务

- 统一检验与登记：✅ 41、42、43 首轮（Claude）。
- 数据：#77 / #74 基本面来源列；重点池资金补满 252 天；小时线 → Codex。
- 重复实现第 3 节 → Claude 逐个小提交（结果不变才合）。
- 失败 / 未运行工作流 → Codex，Claude 复查；`full-report-direction-validation.yml` 由 Claude 删除。
- 两个模型分开成绩单 → 44（Codex）。
- 错误学习自动生成研究任务 → 45（Claude 设计，Codex 接 SEE）。
- 门 2（HMM / GARCH / LightGBM、校准）→ 46，Claude；条件：43 有因子过关。
- 门 3（组合优化、VaR / CVaR、统计套利评估）→ ≥3 个因子过关后。
