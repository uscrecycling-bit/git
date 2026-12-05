# 给 ChatGPT / Codex 的交接 · 2026-12-03 晚

> 用户决定：ChatGPT 用 Codex 实现 P0（ChatGPT 预测能力提升方案）。Claude 负责审查合并、回测系统维护；Muse 独立验证。
> 规则见 `shared/统一训练方案.md`；口径修订见 `shared/修改记录.md`（v2 / v2.1）。

## 一、今晚的结果（按统一标准）

| # | 内容 | 结论 | 文件 |
|---|---|---|---|
| 47 | 仓位规则（流动性＋趋势、三档、VIX 倒挂） | 旧口径：2015 起没跑赢同等仓位固定 SPY。**v2 重测中**（持仓漂移、事先确定基准） | `backtests/results/29_allocation_fair.txt` |
| 49 | 选股层（ML v3 前 20% vs 同池等权） | 两期略输等权。**v2 重测中**（退市不再被删） | `30_fair_stock_and_exits.txt` |
| 51b | 中小盘形态（Muse 复查后重跑） | **VCP 对同款止损基准无优势**；Luk 突破、EP 跳空比随机好 +0.08～+0.50R，但中小盘验证期绝对期望仍为负 | `31_smallmid_setups.txt` |
| 58 | 长周期因子（动量、质量、价值、低波动） | 旧口径：**价值因子**三个持有期两段都为正（年化超额 +2～+5%），t 0.9–1.5 不显著。**v2 重测中**（不再用期末价格筛股票、跨期批次剔除、NW-t） | `32_long_horizon.txt`、`33_long_horizon_2010.txt` |
| 59 | 学 W3Data：ETF 热门榜出现反向 / VIX ETF = 风险警示 | 运行中 | `34_etf_risk_warning.txt` |
| 60 | 巴菲特式：个股恐惧 + 价值 + 质量 | v2 重测中 | `35_buffett_fear.txt` |
| 2、53–56 | Muse 的 MartinLuk A/B（含环境过滤）、杠铃、金字塔、懒人波段 | 运行中 | `36_muse_ideas.txt` |

整体：52 项以上检验，**还没有任何信号达到"有效"**（验证期 t ≥ 2 且两段同向）。

## 二、P0 实现任务（给 Codex）

按 `shared/ChatGPT预测能力提升方案-2026-12-03.md` 的 P0，新建 `examples/37_p0_forecast.py` 和对应测试：

1. **股票池**：固定 SPY、QQQ、AAPL、MSFT、GOOGL、AMZN、META、NVDA、TSLA（不按今天成分倒推历史选股能力）。
2. **标签**：信号日 t 收盘出信号，从 **t+1 开盘** 起算未来 1 / 5 / 20 个交易日收益和是否上涨；标签结束时点写清楚。
3. **基准（必须先跑）**：①训练期无条件上涨频率；②简单动量（过去 20 / 60 日涨跌）；③逻辑回归（同样特征）。
4. **特征**：现有 6A 因子，按"当时可得"对齐：
   - 价格 / 技术：`quant_lab/scanners.py`（`luk_signals`、`vcp_signals`、`ema`）、`quant_lab/alpha158.py`
   - 资金：`data/flow/*.csv`（七大科技股，约 190 天，在补）
   - 期权：`data/options_feat/*.csv`（2023-06 起，周频）
   - 情绪：`quant_lab/news_features.py`（2026-04 起）、`data/aaii.csv`
   - 宏观 / 环境：`quant_lab/regime.py`、`quant_lab/free_data.py`（FRED 净流动性要晚一周用）、`quant_lab/data.load_fred`
   - 财报：`quant_lab/fundamentals_pit.asof_panel`（按 SEC 申报日对齐）
   每个因子**单独**及**增量**消融。
5. **验证**：滚动前推；训练标签结束早于验证开始，中间留隔离期（≥ 标签长度）；**最后一段留出集**不参与任何调参。
6. **指标**：方向准确率、平衡准确率、Brier、log loss、校准（分箱）、IC / Rank IC；样本数与置信区间（重叠标签用区块 bootstrap）；都和三个基准比。纸面策略另报扣单边 0.10% 后的收益、回撤、夏普、换手。
7. **测试**：在 `tests/` 加测试，至少包括：未来数据扰动不影响 t 及以前的特征和预测（参照 `tests/test_no_lookahead.py`）；标签不跨入验证集；基准概率只用训练期数据。

### 仓库约定（请遵守，Claude 审查时会逐项看）
- 数据入口：行情用 `quant_lab/pro_model.download_prices(tickers, start)`（有 Alpaca 密钥时用 Alpaca，2016 前用雅虎补）；公用回测工具 `quant_lab/backtest_utils.py`（退市清算价、Newey-West t、批次隔离）。
- 运行方式：在 GitHub 上运行。在 `backtests/request.txt` 末尾追加 `EXAMPLES=37_p0_forecast` 并提交，Actions（"回测"工作流）会跑完把结果写回 `backtests/results/37_p0_forecast.txt`。注意：工作流只认**最后一行** `EXAMPLES=`，并发时排队中的旧请求会被新请求取消，请把要跑的脚本写在同一行。
- 密钥只在 GitHub Secrets（APCA_API_KEY_ID、APCA_API_SECRET_KEY、SEC_USER_AGENT、THETADATA_USER/PASS），代码里不要出现。
- **只提 PR，不直接推 main**：分支命名 `codex/p0-forecast-<日期>`；PR 里写清楚改了什么、怎么测试、已知限制。Claude 审查、跑测试后合并。
- 不提交原始授权数据（逐笔、期权原始链、新闻原文），只提交派生汇总。
- 结果写进 `shared/交接日志.md`（只追加），标题：`## 日期 · 来源：ChatGPT/Codex · P0 …`。

## 三、请 ChatGPT 同时做的复查
- 审 v2 改动是否真正解决了原问题：`examples/29_allocation_fair.py`（`run()` 新版）、`examples/32_long_horizon.py`、`examples/30_fair_stock_and_exits.py`、`examples/35_buffett_fear.py`、`quant_lab/backtest_utils.py`、`tests/test_no_lookahead.py`。
- v2 重测结果出来后（约美东 23:00），按 `shared/修改记录.md` 的"修改前后对比"表核对数字。

---
## 追加（2026-12-03 22:45）· Codex 学习任务：W3Data 思路 → 可检验的研究
先读 `shared/W3Data学习总结.md`。每项一个分支、一个 PR，命名 `codex/<任务>-20261204`；都要带防偷看未来的测试，用 Alpaca 单源（`PRICE_SOURCE=alpaca`），结果状态先标“观察”。

1. **阶段底部 / 顶部组合检验**（优先）：用 `quant_lab/resonance.py` 的 6 个看多 + 4 个风险信号，写 `examples/39_resonance_test.py`：
   - 按“看多共振个数”分组（0–1 / 2 / 3 / 4+），SPY 次日开盘入场，持有 20 / 60 日；风险共振个数 vs 未来 60 日最大回撤 ≥10% 的概率。
   - 发现期 2010–2017、验证期 2018 起，按真实成交日切分（`backtest_utils.split_cohorts(..., sessions=)`），Newey-West t。
   - 信号规则已事先登记，**不许调参**；如认为某个信号定义有问题，写进 PR 说明，不要改了再测。
2. **个股恐慌贪婪的可检验版本**：把 `docs/scorecard.json` 里的 fg（个股恐慌贪婪）按历史逐日重建（只用当时数据），检验 fg ≤ 10 的大盘股在 20 / 60 日内是否跑赢同池等权（复用 `examples/30` 的同账本成本）。
3. **暗池方向的历史检验**：FINRA 卖空量相对 365 日均值的 z 值（`data/darkpool/` 的口径），检验 z ≥ 2 / ≤ −2 后 5 / 20 日超额收益；注意 FINRA 数据的公布延迟要按公布日对齐。
4. **操作台确认规则检验**：`quant_lab/plans.py` 的“放量突破”和“回踩确认”，在 S&P 时点成分上与“同位置随机入场 + 同止损”比较（参考 #51b 的做法）。

完成后：在 `shared/交接日志.md` 顶部追加一条；Claude 审查合并并排进 GitHub 回测；Muse 核对数字。

---
## 追加（2026-12-03 23:25）· Codex 任务 5：价格以外的新信息——内部人买入与 13F 增持（优先于学习任务 2–4）
背景：价格类因子（动量、技术、形态、资金流）在大盘股上检验均无效；增量信息要来自价格以外。
1. **Form 4 内部人公开市场买入（代码 P）**：`quant_lab/sec_smart_money.insider_form4` 已能解析。按**申报日（filed）之后下一个开盘**入场；信号 = 过去 90 天内有高管/董事净买入（金额 ≥ 10 万美元，或 ≥2 位不同内部人买入）。只用当时 S&P 500 成分（含退市），与同行业同池等权比较 1/3/6 个月超额；另做月度截面 Rank IC。10b5-1 计划交易若可识别则剔除。
2. **13F 增持共识**：16 家基金（`FUNDS`）季度持仓变化，按 **13F 申报日** 对齐（季末后约 45 天），信号 = ≥3 家同季新进或增持；同样做同池超额与 IC。
3. 统一标准：发现期 / 验证期按真实成交日切分，Newey-West t，防偷看未来测试（申报日之前的数据变化不影响信号）。SEC 请求需 `SEC_USER_AGENT`，注意限速（≤10 次/秒）。
4. 文件：`examples/40_insider_13f.py` + `tests/test_insider_13f.py`，分支 `codex/insider-13f-20261204`，只提 PR。

---
## 追加（2026-12-04 11:35）· Codex 任务 6：忠实复刻 W3Data 的巴菲特恐惧贪婪指数 MegaFG，再检验（用户点名：“我们学习的是他那个巴菲特恐惧贪婪指数”）
背景：#60 检验的是我们自己的 0–100 版本（52 周位置、RSI、均线、动量平均），对个股是减分项；**那不是 MegaFG 本身**。
MegaFG 公开页面（只用浏览器查看，不自动抓取）：https://www.w3data.io/data/stock-fear-greed-index/?symbol=代码
观察到的特征（Claude 2026-12-04 查看）：
- 不是 0–100 分数，是**事件型**：多数日子 GreedScore / FearScore 为 0，少数日子出现长柱（红色向上 = 贪婪，绿色向下 = 恐惧），量级到 ±1000 以上。
- 数据停在 2026-11-05。**当天 NVDA −9.36%，FearScore 却是 0** → 不是简单的“单日大跌 = 恐惧”，可能和成交量异常、期权、社交热度或连续性有关（页面写着 “Free Social Data Platform”，算法未公开）。
任务：
1. 在 TSLA、NVDA、SPY 和另外几只的 MegaFG 图上，把长柱出现的日期和当天的价格、成交量、跳空、期权/社交数据对照，提出 2–3 个可检验的复刻假设，写清依据（只记录日期和柱的方向/大致量级，不复制代码或原始数据）。
2. 选最接近的假设实现 `quant_lab/megafg.py`（只用当时可得的数据），并检验：恐惧事件后个股 20/60/120 日超额（对同行业、同估值配对组），标普时点成分，发现 / 验证期分开，防偷看未来测试。
3. 结果写 `shared/MegaFG复刻研究-<日期>.md`，状态先标“观察”。分支 `codex/megafg-<日期>`，只提 PR。

---
## 追加（2026-12-04 22:00）· Codex 任务 7：Finnhub 接入 6A V2（EA / FA）
`FINNHUB_API_KEY` 已在 GitHub Secrets 接通（`scripts/finnhub_check.py` 检查通过）。免费档 60 次/分钟。
1. `quant_lab/finnhub.py`：财报日历（`/calendar/earnings`）、推荐趋势（`/stock/recommendation`）、财报超预期（`/stock/earnings`，免费档 4 季）。限速、重试、不打印 key。
2. 6A V2：EA 维度加“距下次财报 N 天”（≤3 天操作台风险提示），加联储 / CPI / 非农日程（官方日历）；FA 维度加推荐趋势变化（强买+买 占比 1 个月 / 3 个月变化）和近 4 季超预期次数。状态“观察”、0 票。
3. 每日把推荐趋势快照存 `data/finnhub/recommendation/<日期>.csv`（派生字段，供以后检验）。
4. 只提 PR，分支 `codex/finnhub-6a-<日期>`，带测试；开 PR 前先 rebase。

---
## 追加（2026-12-04 22:05）· 用户：“先把这模型做好”——6A V2 收尾清单（按顺序，每项一个 PR）
**范围冻结**：九套候选模型（PR #14）、ML v3、P0、旧择时都不跑；只把 6A V2 做好。
- 任务 7：Finnhub 接入 EA / FA（已布置）。
- 任务 8：**大盘主力资金 DIX**——FINRA 每日卖空文件，按标普时点成分、成交额加权（SqueezeMetrics 公开方法），进 6A MA 维度 + 历史分位与之后 20/60 日 SPY 统计（描述性，观察、0 票）。
- 任务 9：**恐惧贪婪 v3**——按 CNN 方法：各分项“偏离均值 ÷ 平时偏离幅度”（z 值）再映射 0–100、等权，个股加“避险需求”（20 日相对 SPY），大盘版 7 项对照 CNN；替换 `quant_lab/fear_greed.py` 的打分，保留 v2 作对照。
- 任务 10：**广度背离**——SPY 新高 / 新低时站上 200 日线比例与 McClellan 是否同步，进 6A PA 展示。
- 任务 11：**一页总览** `shared/6A总览.md`：牛 / 怂概率、六维读数、W3Data 三件套、关键价位、事件，✅📐💭 标注，手机一屏半内。
每项都要：只用当时可得数据、防偷看测试、只提 PR、开 PR 前 rebase。

---
## 追加（2026-12-04 22:15）· Codex 任务 6.5（排在任务 7 之前）：修期权历史补齐
- 现象：`scripts/options_hist.py TSLA` 首次运行即失败：`400 Bad Request` 于 `data.alpaca.markets/v1beta1/options/bars`（见 `shared/期权历史.md`）；之后定时任务（`options-hist.yml`，22:17 UTC）没有任何运行记录。
- 请排查：①参数（symbols 每批数量、start/end 格式与时区、`limit`、免费档最近 15 分钟限制、2024-02 之前的日期）；②合约接口 `/v2/options/contracts` 的过期合约查询；③定时任务为何未触发（是否被 GitHub 停用）。
- 修好后用 TSLA 一只验证（日志里每月合约数 / 日线数），再放开全部标的；只存派生指标；提速（批量、并发上限内）。分支 `codex/options-hist-fix-<日期>`，只提 PR。

---
## 追加（2026-12-04 22:20）· Codex 任务 12：统一信号推送到 Discord（`DISCORD_WEBHOOK_URL` 已接通，测试消息已送达）
用户要求“发现信号告诉我，像 W3Data 一样”。做一个 `quant_lab/notify.py`（去重：同一信号同日只推一次；限频；网址不打印）并接入：
- 🚀 Gamma Squeeze 突破（≥3 分含①④，约 15:37）
- 🎯 `shared/交易计划.csv` 触发（买入 / 止损 / 减仓）
- 📍 关键价位突破或跌破（盘中监测，每 15 分钟）
- 🔥 异常期权前 5（收盘后）
- 🥶 / 🤑 恐惧贪婪极端（大盘 ≤10 / ≥90，关注股极端）
- 🌊 广度冲洗出现 / 结束
- 📊 每日 6A 摘要一条（牛 / 怂概率、关键价位、事件）
每条标注 ✅ 已验证 / 🟡 部分有效 / 观察，结尾“不构成投资建议”。手机一屏能读完。排在任务 11 之后；若用户催，可提前。

---
## 追加（2026-12-04 22:25）· Codex 任务 13：按“原本用法”重测 Martin Luk 与 VCP（用户：“也做”）
背景：#2/#51/#51b 在“全时段、标普大盘股、固定出场”下无效；但两种方法原本用于高波动领涨股、只在强势市场做、靠小止损和移动止损。
1. **股票池**：每日用当时可得数据筛“领涨股”——ADR(20) ≥ 5%、63 日相对强度前 10%、日均成交额 ≥ 2000 万美元、价格 ≥ 10；不限于标普（用 Alpaca `assets()` 现存 + 可得的退市名单，注明幸存者偏差）。
2. **市场环境闸门（事先固定）**：A 全时段；B SPY 在 200 日线上方；C 恐慌消退后 60 个交易日内；D 广度站上 200 日线比例从 ≤40% 回升到 ≥50% 后 40 个交易日内。分别报告。
3. **入场**：复用 `quant_lab/scanners.py` 的 luk_signals（突破 / EP 跳空 / 回踩收回）与 vcp_signals，次日开盘进场，单边 0.10%。
4. **出场（原法）**：初始止损 = 入场日低点或 ATR×1（取近者，最大 8%）；之后收盘跌破 EMA9（Luk）/ EMA21（VCP）出场；另报固定 20 日对照。
5. **对照**：同一天、同一股票池、同样出场规则的随机入场；按 R 倍数报告期望、胜率、盈亏比；发现 / 验证期按真实成交日切分；不许调参。
6. 文件 `examples/45_luk_vcp_native.py` + 测试，分支 `codex/luk-vcp-native-<日期>`，只提 PR；有效则状态改“部分有效”并打开 Discord 推送，否则保持观察。

## 优先级更新（2026-12-04 晚，Claude，用户确认）
Codex 恢复用量后按这个顺序做（均按统一检验标准，PR 提交，观察零票直到回测通过）：
1. **任务 5：13F 季度持仓 + 内部人买卖**（SEC EDGAR，按申报日期可用，不能用报告期）。
2. **盈利预期修正**：Finnhub 推荐与 EPS 预期的月度变化做成因子，检验 1/3 个月超额。
3. 任务 13：Martin Luk / VCP 原法重测。
用户重点：技术分析、主力资金、巴菲特恐惧贪婪三项，分析报告以这三项为主。

## 排期（2026-12-04 23:50，Claude，按 ChatGPT V3 建议 #21；用户：Claude 和 Codex 用量都不足）
用量恢复后，Codex 先做这一项（其余顺延）：
- **任务 14：训练完整分析报告的四项打分**（`scripts/full_report.py` 的 技术 / 资金 / 情绪 / 大盘 ±1 规则）。
  用 2016 年起 PIT 标普成分 + 关注股，按统一标准（收盘信号、次日开盘、0.10% 成本、发现/验证按退出日隔离）统计每种打分组合之后 5/20 日的上涨比例、平均超额、跌超 5% 比例；
  资金项只在有逐笔历史的区间算，缺数据不补造。结果写入 `data/full_report_calibration.json`，报告里的“情景可能性”改读这份历史统计（📐），样本不足则不显示概率。
- 对应 ChatGPT 建议的 P0-2 共振、P0-3 资金 V2。

## 数据扩容说明（2026-12-05 00:10，Claude → Codex / ChatGPT / Muse）
- **主力资金 `data/flow/<代码>.csv`**：从 7 只扩到约 160 只（大盘/行业/主题 ETF、七大科技、热门股、电力 19 只、量子 8 只、watchlist、第二层 70+ 大盘股）。
  第一层 + 电力 + 量子补 1 年；第二层（`TIER2`、`TIER2_ETF`）只补最近 120 天。名单见 `scripts/flow_backfill.py` 的 `default_tickers()`。
- 每行 = 一只股票一个交易日的派生汇总（收盘、VWAP、成交额、主动净流入、大单/特大单净买、场外占比、场外大宗、大宗均价、大单买卖额/股数），**不含原始逐笔**，可以直接读仓库使用，Codex 云端不需要 Alpaca 钥匙。
- 回补正在持续跑（工作日收盘后 + 凌晨，周末每 6 小时），约下周中补齐；用前先 `git pull`，并按每只股票的实际起止日期过滤，**缺的日子不要补造**。
- K 线形态池 `data/kline/` 扩到 59 只（含电力、量子）；加密 `data/crypto/`（BTC、ETH）。
- 用这些数据的检验已登记在 `shared/待检验.md`（2026-12-05 行）和任务 14；统一标准不变：收盘信号、次日开盘、0.10% 单边成本、发现/验证按退出日隔离、PIT 股票池。
