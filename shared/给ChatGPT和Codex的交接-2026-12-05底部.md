# Codex 任务 31（2026-12-05 10:50，用户：把六七八个技术指标分析好，判断能不能买、还是等底）

共振榜已加 `bottom_check`（`scripts/resonance_board.py`）：底部区（离 60 日高点 ≥10% 或温斯坦 ①④）里打 8 项——止跌、站回 20 日线、RSI 超卖回升、MACD 转强、恐慌放量、站上机构成本（60 日低点起 VWAP）、资金流入、恐慌消退；✅ 可以买 / 🟡 试探 1/3 / ⏳ 等底；止损 20 日最低 −0.5 ATR，最多 8%。信号写入 `data/signals/底部买入.csv`（观察，0 票）。

请回测（长历史、PIT 标普 500 + data/kline 全部，统一标准）：
1. 三档结论各自之后 5 / 20 / 60 日收益、胜率、最大不利波动，和“底部区但 ⏳ 等底”比较（这才是关键：等是不是更好）。
2. 8 项逐个去掉（消融），看哪几项真有用；资金项只在 data/flow 覆盖期内测，注明样本量。
3. 止损 8% 上限 vs 不设上限。
结论写进 `backtests/`，不改票数。排在任务 30 之前（用户最关心）。

# Codex 任务 32（2026-12-05 12:20，用户：全部学完这些书 — Chan / López de Prado / Bulkowski / Van Tharp）
1. **防过拟合（最先做）**：所有已有和新回测都用 `quant_lab/overfit.py`：报告测试次数 N 和 Deflated Sharpe（≥0.95 才算可信）；可能时算 PBO（CSCV 法）。重新审视已验证的三项（价值、恐慌消退、波动预测）和 🟡 广度冲洗。
2. **三重障碍标签**：止盈 2R、止损 1R、最长 20 日，重测底部判断（任务 31）、共振榜🟢、💪强势股、🏆欧奈尔候选；再做元标签：主信号定方向，资金 + 情绪 + 大盘状态用逻辑回归决定做不做（walk-forward + purged_splits）。
3. **趋势型 / 回归型（Chan）**：每只股票滚动 1 年算半衰期和 Hurst；检验突破类书本信号在趋势型、反转类在回归型是否更好。
4. **形态统计表（Bulkowski）**：每个书本信号：样本数、5/20 日胜率、平均收益、失败率（触发后反向 ≥5%）、回抽率；写 `shared/形态统计表.md`。
5. **成绩单加 R 倍数（Van Tharp）**：每个模型的平均 R、SQN。
新信号一律观察（0 票）。

# Codex 任务 33（2026-12-05 12:25，用户：整套 VCP 需要学习）：完整版 VCP（米勒维尼 SEPA）
旧版 `quant_lab/scanners.vcp_signals` 用“60 天切 3 段”近似，大盘股 97 次无效（`13_vcp_test.txt`）。按原书重做：
1. **真实收缩**：用摆动高低点（左右各 5 日）识别 2–6 次回调，每次回调深度比上一次小（典型 25%→15%→8%→3%），第一次 ≤35%，最后一次 ≤10%；每次收缩的低点抬高。
2. **缩量**：最后一次收缩里成交量明显萎缩（低于 50 日均量 30% 以上的日子 ≥3 天），可以出现“口袋枢轴”。
3. **枢轴突破**：收盘站上最后一次收缩的高点，量 ≥ 50 日均量 1.4 倍；离枢轴 >5% 不追。
4. **前提**：趋势模板 8 条 + RS ≥70；基本面（SEC 按申报日）盈利、营收加速可选加分。
5. **卖出**：止损在最后收缩低点下方（≤8%）；盈利 2–3 倍风险时先卖一部分；跌破 50 日线或高潮放量后离场。
6. **回测分组**：大盘股（标普 500）和中小盘成长股（data/kline 全部 + 罗素中盘）分开；统一标准 + Deflated Sharpe。
写进 `quant_lab/vcp.py`，共振榜书本信号加“VCP 形成中 / VCP 突破”。排在任务 31、32 之后。

# Codex 任务 34（2026-12-05 13:50，用户：三套模型要分开）：代码整理成“一个数据层 + 三个模型 + 输出层”（排在任务 31 之前）
**只整理，不改逻辑**：整理前后共振榜、完整报告、信号文件的输出必须逐字一致（用 2026-12-04 的数据对比，写进 PR）。同一个仓库，不拆仓库。
```
quant_lab/features/      ① 数据层：所有信号只算一次 → signal_matrix（技术 / 资金 / 情绪 / 基本面 / 大盘）
quant_lab/models/sixa/   ② 6A 模型（正式，只用已验证的部分计票）——现有 quant_lab/sixa.py、scripts/sixa_v2.py 迁入
quant_lab/models/dadao/  ③ 大道至简模型（五问：five_questions、decide、底部 / 顶部判断、趋势总分）
quant_lab/models/simons/ ④ 西蒙斯模型（18 信号多信号分 + 六位大师分 MASTER_SIGNALS、以后的 IC 加权）
scripts/                 ⑤ 输出层：resonance_board.py（只负责组装和排版）、full_report.py、paper_portfolio.py
```
- 每个模型对外只暴露一个函数：输入 signal_matrix 的一行（或整张表）+ 大盘状态，输出 {结论 / 分数, 理由}。
- 成绩单模型名固定：`6A`、`大道至简`、`西蒙斯多信号`、`大师综合`（`整合模型.csv` 改名 `大道至简.csv`，旧文件保留历史）。
- 每个模型目录放一个 README.md：方法、信号、状态（✅ / 💭）、负责的大师。
- 测试：每个模型至少 3 个单元测试（给定输入 → 固定输出）。

> **任务 34 更新（2026-12-05 14:25，用户定为两个模型）**：目录改为 `quant_lab/models/dadao/`（大道至简，**含 6A**：sixa 迁入为其大盘与已验证因子子模块）和 `quant_lab/models/simons/`；最终结论 `final_call` 放在 `quant_lab/models/final.py`。成绩单模型名：`大道至简`、`西蒙斯多信号`、`三合一`（改名“最终结论”，旧文件保留）。

## 数据中心扩充队列（Claude 2026-12-06 排；用户：“自动化自己增加数据，不需要我管”）
按顺序做，每项单独 PR（只写派生汇总、按申报 / 发布日可用、登记进 docs/SSD_DATA_DICTIONARY.md 和 data/prices_manifest.json、接进每周或每日工作流）：
1. **内部人买卖**（SEC Form 4，全部股票，按申报日）→ Release `insider_pit.parquet`（复用 `quant_lab/sec_smart_money.insider_form4`）。
2. **做空余额**（FINRA 每月两次，全部股票，按公布日）→ `short_interest.parquet`。
3. **机构持仓 13F**（按季、按申报日，主要基金的增减持）→ `inst_13f.parquet`。
4. **ETF 资金流**（份额 × 净值变化推算的净申赎，全部美股 ETF）→ `etf_flows.parquet`。
5. **经济日历**（CPI、FOMC、非农、GDP 等发布日）→ `data/macro/econ_calendar.csv`。
6. **国会议员交易**（公开披露）→ 观察用。
期权历史、主力资金已自动每天各扩 10 只（`quant_lab/auto_expand.py`），不用排。周六 Claude 定时任务会检查进度。

## 新任务（2026-12-06，用户“做”）：CME 每日公报每天存档

- 背景：CME Daily Bulletin 免费，但网站只放最新一天（第二天被覆盖），历史要付费（DataMine）。所以**从现在起每天存**，攒历史。
- 取：`https://www.cmegroup.com/daily_bulletin/current/` 下的分节 PDF（终版约芝加哥时间 10:00 发布；初版约 00:00）。先做：
  - PG01C 股指期货 / 期权汇总（ES、NQ、MES、MNQ 成交量、持仓量及变化）
  - ES、NQ 期权按行权价的看涨 / 看跌持仓量（对应分节页，用 Section00 目录页查页号）→ 算期货 put/call wall
  - 10 年美债、30 天联邦基金期货结算价 / 持仓（PG02A、Section10）
- 存：只存解析出的汇总数到 `data/cme/`（按日一行或长表），**不提交原始 PDF**；工作流每个交易日美东 12:30 跑一次（取终版），失败由 `scripts/data_watchdog.py` 重跑（加进 CHECKS）。
- 解析用 pdfplumber / pdftotext；单元测试用一页样例文本。可用时间：t 日数据 t+1 上午可用，回测按此对齐。
- 观察用，0 票；攒满 3 年再进每月检验。

## 审核流程（2026-12-07，用户定）
- GitHub 上的 `@claude` 自动审核不可用（仓库没有 `CLAUDE_CODE_OAUTH_TOKEN`），**不要再在 PR 里 @claude**。
- 交 PR 后由用户在聊天里告诉 Claude（“codex有”），Claude 审核并合并到 main。
- 已合并：#79（任务 37，按分支合并，PR 头被误推所以显示关闭）、#80（34 PR-A）、#81（36）、#82（38）。#77 待按审核意见修改。下一步：任务 39；DPM PR-B。
- **不要强推已开 PR 的分支到 main 的提交**（#79 就是这样被自动关闭的）。

## SQRC V2.0 第一批（2026-12-07，用户定）
任务书：`shared/设计/SQRC-V2.0-实施任务书-P0.md`。顺序：任务 39（原主线）可并行；**任务 40 审计差距表 → 41 封存数据 + 测试登记表 → 42 MRE 统计库**，三项合并后才开始 43（Alpha 批量研究）。


## SEE 周报任务（2026-12-12，Claude 周六例行）
1. **Issue #88**（PR，分支 `codex/see-pit-forecast-fields-<日期>`）：每日 SEE 预测存档加点时字段（industry_pit、market_cap_bucket_pit、beta_bucket_pit、volatility_bucket_pit、liquidity_bucket_pit），只写预测当日可得值，旧记录留空**不回填**；附覆盖率审计和“不回填”测试。检验标准：测试证明修改历史分类不会改变已存记录；`python -m pytest -q` 通过。
2. **AOE 告警去重**（#86/#90 重复引出）：`forecast_skill_nonpositive` 按 kind 去重（已有开放 Issue 就评论更新、不新开）；开 Issue 的门槛改为最近 252 条损失差 NW t（滞后 20）显著 >0（p<0.01）。误差分层筛选（#87 类）也加同样的显著性门槛。依据：`backtests/SEE预测校准审计-2026-12-12.md`。
3. **Issue #64 第 2 项**：现任冠军（价值因子 100%）的点时历史评分 / 收益 / 换手 / 行情状态记录，供每月挑战者同日同基准比较；缺数据就写 blocked，不造数。

## SEE 周报任务（2026-12-19，Claude 周六例行）
- **12-12 三项仍未开始，优先第 2 项告警去重**：本周同一 `forecast_skill_nonpositive` 告警又重复开了 #91、#108、#110（已作为 #86 重复关闭）。检验标准不变：同 kind 已有开放 Issue 只评论不新开；开 Issue 门槛 = 最近 252 条损失差 NW t（滞后 20）显著 >0、p<0.01；测试覆盖“已有开放 Issue 不新开”和“不显著不开”。
- **论文入库编号**：`knowledge_learning` / `paper_scout` 写 `data/knowledge/papers.csv` 时 arxiv_id 要按字符串读写（现有 `2612.2352` 应为 `2612.23520`），修复并补测试，旧行改正。
- **FRED 403（12-19 起）**：`quant_lab/data.load_fred` 已由 Claude 加 User-Agent 和可选 `FRED_API_KEY` 官方 API 回退；若下一次运行仍 403，把所有 FRED 调用改走官方 API（需用户在 Secrets 加 `FRED_API_KEY`，免费申请），并在数据看门狗里单列 FRED 状态。
