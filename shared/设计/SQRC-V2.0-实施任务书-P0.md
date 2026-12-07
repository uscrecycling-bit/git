# SQRC V2.0 实施任务书 · 第一批（P0 基础）· 2026-12-07

用户定的六项重点（按依赖顺序）：① 科学训练与独立回测体系 → ② 数学与统计研究引擎（MRE）→ ③ Alpha 超额收益研究 → ④ 西蒙斯模型、幸运模型分开完善 → ⑤ 自动学习、纠错、模型竞争 → ⑥ 十大专业功能系统（以 ChatGPT 的 `shared/设计/SQRC总体升级框架-V2.0.md`（PR #84）第三节为准：Data、Market Regime、Multi-Factor、TA、Money Flow、Forecast、Backtesting、Portfolio、Risk、Self-Evolution；V1.0 第 96 行那十个改称“SEE 内部模块”），**不另起炉灶**，由前五项落地。

**核心目标（验收总线）**：一年内找到 ≥3 个两段都通过（含多重检验校正）的因子，并在 Alpaca 模拟账户扣成本后连续 3 个月跑赢 SPY。系统建设都为这个目标服务。

分工：Codex 开发（每项一个 PR，不在 PR 里 @claude，交了由用户转告）；Claude 审核合并；ChatGPT 独立复查；Muse 策略研究。规则不变：不用未来数据、统一回测口径、缺数留空、新信号 0 票、不加付费、不改正式权重、不交易。

---

## 任务 40　现有系统审计 + 差距表（先做，只读）（✅ Claude 2026-12-07：`reports/审计/SQRC-V2-差距表.md`）

- 产出 `reports/审计/SQRC-V2-差距表.md`：逐项列出 V2.0 十大专业功能系统、十二数学体系（只列现状）、SEE 内部十模块和六项重点，同时审计 PR62/65/66/67/68/69 的落地情况，每项写：现有代码 / 工作流 / 数据（路径）、是否自动运行、最近一次成功运行、缺什么、建议复用还是新写。
- 同时列出**重复实现**（同一件事两处写，例如 P/C 写入、IC 计算、分位函数），给出合并建议。
- 验收：表格覆盖 `quant_lab/`、`scripts/`、`examples/`、`.github/workflows/` 全部文件；每个“缺”都对应后续任务编号。不改代码。

## 任务 41　统一回测验证标准（✅ `run_study` 已由 Claude 2026-12-07 写好，见任务 43）：封存数据 + 测试登记表（✅ Claude 2026-12-07 已做第一版：`quant_lab/research_protocol.py`、`quant_lab/mre/multitest.py`、`monthly_ic_data_center.py --research`；`run_study` 通用入口和 62_pc_vix 接入留给 Codex）

- `quant_lab/research_protocol.py`：
  1. **封存段**：2025-07-01 起的数据为最终验证段（常量，可配置但改动需用户批准）。发现期 / 验证期研究**不得触碰**封存段；只有“晋级评审”时运行一次，结果写入登记表，不得反复调参后重跑。
  2. **测试登记表** `data/research/test_registry.csv`：每次检验（任何人、任何脚本）追加一行：时间、提交哈希、研究名、因子名、参数、样本区间、股票池、持有期、n、均值、NW-t、p、是否触碰封存段。
  3. **多重检验门槛**：按登记表里同一研究族的测试总数做 Holm / Bonferroni，以及全库 Benjamini–Hochberg FDR 两套，报告里同时给出。
  4. 统一入口 `run_study(signal_fn, ...)`：t 日收盘信号 → t+1 开盘入场 → 0.10% 单边 → `split_cohorts(sessions=)` → NW-t → 自动登记。
- 改造：`examples/monthly_ic_data_center.py`、`examples/62_pc_vix_study.py` 至少两处接入 `run_study` 和登记表作为示范。
- 验收：单测覆盖“触碰封存段会报错”“登记表追加不覆盖”“多重检验结果正确”；两处示范结果与原结果一致（数字对得上）。

## 任务 42　MRE 数学与统计库（第一版）（✅ Claude 2026-12-07 完成：`quant_lab/mre/`、`tests/test_mre.py`；重复实现剩 `forecast_review._brier` 待任务 40 列入）

- `quant_lab/mre/`，只放被多处用到的纯函数，每个函数写公式（docstring 里 LaTeX 或文字），带单测：
  - 横截面：Spearman / Pearson IC、IC 衰减、ICIR、分组收益（单调性检验）、换手率
  - 时间序列：Newey–West（自动滞后 + 手动）、块自助法置信区间、滚动分位（只用过去）
  - 多重检验：Holm、Bonferroni、BH-FDR（✅ 已在 `quant_lab/mre/multitest.py`）、Deflated Sharpe Ratio
  - 概率：Brier、对数损失、可靠性曲线、等渗回归校准
  - 市场状态：SPY 与 200 日线 + 趋势 + 波动三态（复用 `quant_lab/regime.py`，不重写）
- 把任务 40 找到的重复实现改为调用 MRE（每处一个小提交，结果不变）。
- 验收：每个函数对照已知答案（教科书例子或 scipy / statsmodels）误差 < 1e-8；全仓 pytest 通过。

## 之后（任务 40 差距表出来后再细化）

- 任务 43　Alpha 研究批量化：用 41 + 42 跑全部候选因子（暗池 7、基本面 5、期权、技术、DPM 因子库），结果进登记表；Claude 已合并的 PR #78 / `quant_lab/extra_factors.py` 是起点。
- 任务 44　西蒙斯模型 / 幸运模型分开训练与成绩单（各自 `data/model_registry.json` 条目、各自成绩单）。
- 任务 45　SEE 错误学习：成熟预测自动归因（哪个因子 / 哪种市场状态错），生成新研究任务。
- 任务 46　MRE V2.0（用户 2026-12-07 提案，PR #84 评论）：① 登记表加列（假设、数据快照 SHA、随机种子、试验预算、失败原因），每个研究族先登记试验预算，变体全部计入 Holm 与 DSR 的 n_trials；② P1 基准模型（等权、历史概率、Logistic、Ridge）进 `quant_lab/mre/`；③ P2（HMM / Kalman / GARCH / LightGBM）只在 43 之后，验证期须胜过等权与 Ridge 基准；统计套利 / 协整等 G1 达成后再评估（缺借券成本）。复用 41、42，不另建注册表。

阶段门：P0（40–42）全部合并 → 才开始 43；P1 出现 ≥3 个通过因子 → 才开始组合优化 / 风险预算（P3）。

---

## 任务分配（2026-12-07，用户：“现在安排任务”“你在做数学 AQMRE”“数学已经建立起来，你负责这块”）

定位：专业的自主量化金融研究中心，AQMRE 是核心。**AQMRE 全部由 Claude 负责开发和维护**（任务 40、43、46 及门 2 / 门 3 的数学部分）。所有检验接 `research_protocol`：先 `set_budget` 登记假设和试验预算，`run_study` / `register` 登记结果，研究数据截到封存段（2025-07-01）之前。

| 谁 | 任务 | 门 |
|---|---|---|
| **Claude（AQMRE 负责人）** | ✅ 统计库（42）、试验预算与登记表加列、简单基准（等权 / 历史概率 / Logistic / Ridge）、`run_study` 统一入口、`scripts/alpha_batch.py` + 工作流“AQMRE 因子批量检验”（43 首轮）<br>⏳ 任务 40 差距表 → 43 结果解读 → 门 2：HMM 市场状态、GARCH、LightGBM 因子交互（须胜过等权与 Ridge）→ 门 3：组合与风险；每月封存段复核结果报用户；审核合并全部 PR | 1→3 |
| **Codex** | ① #77 按两条 P1 修改 ② 任务 39 六位大师回测，规则用 Muse《大师规则预注册》，经 `run_study` 跑并登记 ③ 任务 44 西蒙斯 / 幸运模型分开成绩单 ④ 重点池资金补满 252 天（#83）+ 小时线采集。**不写 AQMRE 数学代码**，用它 | 1 |
| **ChatGPT** | ① 按 PR #84 意见改 AQMRE 方案（阶段门、砍工具、示例时点、看板加试验次数）② #67 + #68 合并为一个 BCM/TCM 方案，收窄到六位大师 ③ 门 2 预注册：HMM / GARCH / LightGBM 各写假设、特征、参数上限（= 试验预算）、对照基准 ④ 晋级独立复查 | 1→2 |
| **Muse** | ① 把已完成的 5 份研究推到 `shared/研究/` ② 给每个因子族写试验预算建议 ③ 12/7 收盘后核对 6A 第一份真实报告；12/11 给 Claude 判断打分 ④ 每周预测错误复盘 | 1 |

规则不变：不用未来数据、缺数留空、新信号 0 票、不加付费、不改正式权重、不交易；晋级须用户批准。
