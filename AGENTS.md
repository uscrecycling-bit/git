# 给 AI 智能体的使用说明（Claude / Muse / ChatGPT / Codex / 其他）

> **新对话先读 `shared/从这里开始.md`（恢复记忆）。**
> **核心系统（2026-12-24 用户改定）**：SQRC 自己的操作系统，不按大师。必读 `shared/设计/SQRC-V3.0-统一框架.md`（总框架）、`shared/每日操作系统.md`、`shared/设计/SQRC操作系统-V2.0.md`、`shared/大盘分析模板.md`。`shared/核心系统-大师方法.md`、`shared/股票分析方法.md`、`shared/三套模型.md` 保留作研究和报告格式参考，冲突时以操作系统为准。

这个仓库是一个美股量化研究系统（6A 框架：FA 基本面、TA 技术、MA 资金、SA 情绪、PA 政策、EA 事件）。
任何 AI 智能体都可以按下面的方式**读取结果**或**运行模型**。只做研究，不碰真实账户，不构成投资建议（唯一例外：Alpaca 模拟账户 paper trading，用户 2026-12-06 批准）。

## 统一框架协作协议（用户批准）
- 所有 Agent（Claude、Codex、Grok Bot、Muse、ChatGPT 及其他）每次开始 SQRC 任务前，读取 main 最新 `shared/设计/SQRC-V3.0-统一框架.md`，记录版本或 commit SHA；无法读取则明确说明，不假定已同步。
- 任务须对应统一框架的引擎及模块编号；期权研究使用 SQRC-OIE O01–O19，日常报告优先 O02/O03/O04/O06/O05。先查现有代码、研究登记和开放 PR，避免重复开发。
- 沿用既有分工、数据中心、算法知识库及归档规范；研究交付注明数据日期、算法假设、测试证据、局限与独立审核状态。
- 未通过 AQMRE 晋级门及用户批准，不修改正式权重或交易规则；新增历史回测、付费订阅须另获批准。原始授权数据仅留获准私库，不进公开库或 Discord。
- 本协议不改变既有合并权限，也不代表任何 Agent 已实际同步；每个 Agent 须自行确认读取结果。

## 1. 只读结果（最简单，不需要运行任何代码）
| 想要什么 | 读哪个文件 | 格式 |
|---|---|---|
| **6A V2 统一结果（所有 AI 的主入口）** | `docs/sixa.json` | 2.0 JSON，含真实数据日期、观察、正式评分份额；见 `shared/6A-V2整合说明.md` |
| 每只股票的评分、恐惧贪婪、暗池、IV、最近支撑/阻力和概率 | `docs/scorecard.json` | JSON，每只股票一条记录 |
| 盘中大盘、七大科技股、价位触发 | `shared/盘中.md` | Markdown |
| 收盘后价位提醒 | `shared/提醒.md` | Markdown |
| 各项研究结论（最新在最上面） | `shared/交接日志.md` | Markdown |
| 哪些信号测过、有效还是无效 | `shared/待检验.md` | Markdown 表格 |
| 关键价位清单 | `shared/监测价位.csv` | CSV：代码,价位,方向,说明 |
| 主力资金逐日汇总（约 160 只，持续回补） | `data/flow/<代码>.csv` | CSV：收盘、VWAP、主动净流入、大单净买、场外大宗等 |
| 完整分析报告（模型自动生成，含技术图、资金图） | `shared/分析报告/<代码>.md`、`reports/full/` | Markdown + PNG |
| 单只股票的详细报告 | `backtests/results/{stock,tech,vol,senti,levels,hourly}_<代码>.txt` | 文本 |
| 回测和检验结果 | `backtests/results/NN_*.txt` | 文本 |

公开仓库可直接用原始地址读取，例如：
`https://raw.githubusercontent.com/uscrecycling-bit/git/main/docs/scorecard.json`

## 2. 让 GitHub 运行模型（不需要本地环境）
- **快速报告**：Actions → “快速报告” → Run workflow，选类型（hourly / levels / tech / volume / sentiment / stock / scorecard），填股票代码。
  API 方式：`POST /repos/uscrecycling-bit/git/actions/workflows/quick-report.yml/dispatches`，
  body：`{"ref":"main","inputs":{"report":"levels","tickers":"NVDA TSLA"}}`
- **回测 / 研究**：在 `backtests/request.txt` 末尾追加 `EXAMPLES=<脚本名>` 和 `STOCKS=<代码>` 并提交，结果写回 `backtests/results/`。
- 需要仓库写权限（细粒度 token，只授权本仓库 Contents 读写 + Actions 写）。

## 3. 本地运行
```bash
git clone https://github.com/uscrecycling-bit/git && cd git
pip install -r requirements.txt
python scripts/levels_report.py NVDA        # 阻力/支撑 + 资金
python scripts/scorecard.py                 # 评分卡 → docs/scorecard.json
python examples/14_ml_model.py              # 自己的 ML 模型（LightGBM 前进式）
```

## 4. 协作规则
- **先读 `shared/统一训练方案.md`**：想法登记格式、统一检验标准、统一信号格式（`data/signals/*.csv`）、合并与晋级规则都在那里。
- 结论以回测为准：没有经过检验的信号只能叫“观察”。新想法写进 `shared/待检验.md`。
- 只追加、不删除别人在 `shared/` 里写的内容。
- 代码改动（`scripts/`、`quant_lab/`、`examples/`、`.github/`）：Claude 可直接改；**Codex 和其他 AI 只能新建分支提 PR**，附测试，由 Claude 审查合并。
- 不提交密钥、账号或个人信息；密钥只放 GitHub Secrets。
- 不代替用户下单、发消息或做交易决定。

Muse 的详细分工见 `shared/给Muse的说明.md`；ChatGPT 的见 `shared/给ChatGPT的说明.md`。

## 5. 给 Codex（自动读取本文件）
1. 当前任务见 `shared/给ChatGPT和Codex的交接-2026-12-03.md`：第二节 P0 预测实验（`examples/37_p0_forecast.py` + `tests/test_p0_forecast.py`）。
2. 分支命名 `codex/<任务>-<日期>`，例如 `codex/p0-forecast-20261204`；**不要推 main**。
3. 提交前本地跑 `python -m pytest -q`，全部通过；不能用未来数据（标签从 t+1 开盘价起算，特征只用 t 日收盘前可得的数据）。
4. 取价格用 `quant_lab.pro_model.download_prices`；回测工具用 `quant_lab/backtest_utils.py`（`exit_prices`、`newey_west_t`、`split_cohorts`）。
5. 需要在 GitHub 上跑：PR 合并后由 Claude 写 `backtests/request.txt`（所有脚本写在**同一行** `EXAMPLES=`，分开提交会被并发取消）。
6. 不提交密钥、原始授权数据（逐笔、原始期权链、新闻全文）；只提交派生汇总。
7. PR 说明里写：改了什么、测试结果、已知局限；并在 `shared/交接日志.md` 顶部追加一条。
8. **在 Codex 云端训练**：Codex 环境的 agent 阶段默认没网、也读不到 Secrets，所以数据在 setup 阶段预取。
   - Environments → Setup script 填：`bash scripts/codex_setup.sh`（装依赖 + 预取价格和历史成分股到 `data_cache/`）
   - Environment variables 填：`PRICE_CACHE=data_cache/prices.pkl`、`MEMBERS_CACHE=data_cache/members.pkl`
   - Secrets（用户自己填，可选）：`APCA_API_KEY_ID`、`APCA_API_SECRET_KEY`；不填则用雅虎数据
   - 之后 `download_prices` 和 `load_members` 自动读缓存，离线也能训练；缓存不提交
9. **避免合并冲突**：开 PR 前先 `git fetch origin && git rebase origin/main`。`shared/交接日志.md` 和 `shared/待检验.md` 经常被多方同时修改：只在**文件顶部（交接日志）或表格末尾（待检验）追加**，不要改动已有行。

## 真人信号不进公开库（用户 2026-12-06）
- 群友 / 老师等真人的任何信号、操作、计划、方法摘录（含匿名代号）**一律不进公开库**，只放私人库 `uscrecycling-bit/gittest1` 的 `真人信号/`。公开库只放通用规则（不标来源）。
