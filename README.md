# quant_lab · 多因子量化学习项目

参考 Megapro "6A 投资系统"的架构思路（六类因子分开建模，再合成信号），用原创代码实现的学习项目。
Megapro 原仓库的分析笔记和链接见 [megapro-6a-notes/](megapro-6a-notes/README.md)。

> 仅供学习，不构成投资建议。

## 安装

```bash
pip install pandas numpy yfinance pytest
```

## 运行

```bash
python -m pytest tests -q              # 单元测试，用合成数据，不需要联网
python examples/01_rsi_backtest.py     # RSI 低买高卖 vs 200 日均线，SPY 2019–2021
python examples/02_multifactor.py      # 20 只 ETF 多因子选股，样本内/样本外对比
```

示例 1 可以换标的和时间：`--ticker QQQ --start 2015-01-01 --end 2024-12-31 --test-start 2016-01-01`，
也可以读本地数据：`--csv 你的文件.csv`（列：日期, Open, High, Low, Close, Volume）。

`PRICE_SOURCE=alpaca` 只使用 Alpaca SIP 行情（2016-01-04 起）。离线训练前，使用同一设置运行 `python scripts/prefetch_prices.py data_cache/prices.pkl 2016-01-04`，再将 `PRICE_CACHE` 指向该文件。`PRICE_SOURCE=alpaca_spliced` 保留旧的 2016 年前 Yahoo 补齐方式。

COT 回测按 CFTC 发布日期对齐，当前覆盖 2025 年第四季度的补发批次和 2026 年公告日程。扩展历史回测时，在日历补入对应的报告日与经核实的发布日期。[仓库发布日历](data/macro/cot_release_calendar.csv) · [CFTC 日历](https://www.cftc.gov/MarketReports/CommitmentsofTraders/ReleaseSchedule/index.htm) · [2025 年补发日程](https://www.cftc.gov/PressRoom/PressReleases/9147-25)

## 目录

| 文件 | 作用 |
|---|---|
| `quant_lab/data.py` | 数据加载（yfinance 或 CSV） |
| `quant_lab/indicators.py` | RSI、动量、均线、量比 |
| `quant_lab/strategies.py` | 单标的择时策略，输出 0~1 目标仓位 |
| `quant_lab/backtest.py` | 回测引擎和统计指标 |
| `quant_lab/factors.py` | 多因子：计算、IC 检验、标准化、合成、选股组合 |
| `quant_lab/event_study.py` | 事件研究：超额收益、CAR、t 值、随机日期安慰剂检验、月相日期 |
| `quant_lab/sec_edgar.py` | SEC 官方接口：Form 4 内部人交易、13F 持仓解析、内部人净买入因子 |
| `quant_lab/notify.py` | Discord 信号推送（webhook 从环境变量读取，默认只打印） |
| `quant_lab/tmg.py` | TMG 模型：主题 + 护城河 + 成长，按申报日对齐；和技术面合成"6A 总分" |
| `quant_lab/six_a.py` | 完整 6A 模型：四个选股因子 + 两个择时因子，滚动 IC 加权 |
| `quant_lab/volume_monitor.py` | 每日成交量监控（GitHub Actions 自动运行） |
| `quant_lab/pro_model.py` | 机构式多因子模型：S&P 500、行业中性、风险约束、成本模型 |
| `tests/` | 42 个单元测试，包括"未来函数"检测，不需要联网 |

## 机构式模型（示例 6，`quant_lab/pro_model.py`）

```bash
export SEC_USER_AGENT="你的名字 你的邮箱"   # 可选，不设置只用价格类因子
python examples/06_institutional_model.py
```

| 层 | 内容 |
|---|---|
| 股票池 | S&P 500 当前成分股（来源 datasets/s-and-p-500-companies，CC-BY-SA 4.0），剔除股价 < $5 和成交额最低 10% |
| Alpha | 价值（E/P、B/P、S/P）、质量（GP/A、ROE、毛利率稳定）、成长（营收增速）、动量（12-1）、低风险（低波动、低 beta） |
| 标准化 | 去极值 1%/99% → 行业内 z 值 → 类内平均 → 再行业中性；五类等权或前进式 IC 加权 |
| 组合 | 每行业选前 20%，持有的在前 30% 就保留；行业权重 = 可投资池占比；行业内逆波动加权；单只 ≤ 3% |
| 成本 | 按成交额分档：5 / 8 / 15 个基点 |
| 模拟 | 月末出信号，次日开盘成交；月内权重随价格漂移 |
| 评估 | 月度 IC 与 t 值、行业内五分位多空、信息比率、跟踪误差、beta、分年度、换手 |

真实数据结果见 [backtests/结论.md](backtests/结论.md)。

## 完整 6A 模型（示例 5，`quant_lab/six_a.py`）

```bash
export SEC_USER_AGENT="你的名字 你的邮箱"   # 不设置也能跑，只是跳过基本面
python examples/05_six_a_model.py
```

| A | 作用 | 用什么数据 | 怎么算 |
|---|---|---|---|
| FA 基本面 | 选股 | SEC 年报 + 价格 | 盈利收益率（净利润 ÷ 市值）+ TMG 的护城河和成长 |
| TA 技术面 | 选股 | 价格 | 12 个月动量，跳过最近 1 个月 |
| MA 资金流 | 选股 | 成交量 | 近 5 日均量 ÷ 近 60 日均量 |
| EA 事件 | 选股 | 价格 | 季节性：过去 5 年"下个月"的平均收益 |
| SA 情绪 | 仓位 | VIX | VIX 在过去一年的分位，极度恐慌且趋势向下时减仓 |
| PA 政策 | 仓位 | FRED 利率 | 10 年期利率 3 个月内快速上升、收益率曲线倒挂时减仓 |

- **选股权重**：每个因子的权重 = 过去一年已经实现的平均 IC（负的记 0），每天更新。也可以用 `fixed_weights` 手动指定，或用 `adaptive_weights=False` 改成等权。
- **总仓位**：从 100% 开始，大盘跌破 200 日均线 −30%，再叠加情绪和政策信号，最低保留 30%。
- **回测对比**：含择时、不含择时、等权全部、SPY 四条线，分样本内和样本外。
- **最新选股**：列出每只股票的总分、各因子分数和目标仓位。

注意：在随机数据上测试时，自适应权重会在各因子之间来回跳。这说明 IC 加权也会追逐噪音，因子太少或数据太短时，等权往往更稳。

## 建模流程（示例 4）

```bash
export SEC_USER_AGENT="你的名字 你的邮箱"
python examples/04_tmg_6a_model.py
```

1. **数据**：价格来自 yfinance，年报来自 SEC companyfacts 接口（免费）
2. **主题 T**：你在 `THEMES` 里给股票打标签，在 `CHOSEN` 里选看好的主题
3. **护城河 M**：毛利率水平、毛利率稳定性、ROE
4. **成长 G**：3 年营收年化增速、1 年营收增速
5. **技术面**：12 个月动量（跳过最近 1 个月）
6. **合成**：每个指标先做横截面标准化，TMG 和技术面各占一半
7. **检验**：先看样本内每个分数的 IC，有预测力的才保留
8. **回测**：每月选前 5 只，和等权持有全部对比，分样本内和样本外

关键细节：财报按**申报日**的第二天才开始使用；同一财年后来被重述的数字不用，只用第一次公布的值。这两点保证回测时不会用到当时还看不到的信息。

## 和 Megapro 10 个仓库的对应关系

| Megapro 仓库 | 这里的原创模块 | 修正了什么 |
|---|---|---|
| Technical-Analysis | `backtest.py` `strategies.py` | 未来函数、交易成本、夏普比率、基准 |
| MoneyFlow-Analysis | `sec_edgar.py` | 股票奖励被当成买入、投票权字段写反、13F 单位过时、改用官方 XML |
| Event-Analysis（月相） | `event_study.py` | 没有基准、没有显著性检验、周末事件被丢掉 |
| Data-Analysis | `factors.ic_report` | 不再拿价格和同期指标算相关，改为算和未来收益的相关 |
| Discord-Bots | `notify.py` | 不再把 webhook 写进代码 |
| Fundamental / Sentiment / Political-Policy | 待做 | 原仓库只有 README |
| Broker-APIs | 不做 | 涉及真实下单，学习阶段不建议 |

详细分析见 [megapro-6a-notes/README.md](megapro-6a-notes/README.md)，全部来源链接见 [megapro-6a-notes/SOURCES.md](megapro-6a-notes/SOURCES.md)。

## 更多示例

```bash
python examples/03_moon_event_study.py   # 重新检验月相效应（SPY 2000–2025）

# 内部人交易（需要设置身份，SEC 要求）
export SEC_USER_AGENT="你的名字 你的邮箱"
python -c "from quant_lab import sec_edgar as s; print(s.fetch_insider_trades('AAPL', 20))"
```

## 相比 Megapro BLSH_Tester 修正了什么

| 问题 | 原代码 | 这里的做法 |
|---|---|---|
| 未来函数 | 当天收盘出信号、按当天收盘价成交 | 收盘出信号，**次日开盘**成交 |
| 交易成本 | 不计 | 默认单边 5 个基点（万分之五），可调 |
| 夏普比率 | 按每笔交易收益算，不年化 | 按日收益算，乘以 √252 年化 |
| 基准 | 无 | 每次都和买入持有对比 |
| 指标 | 只有胜率、盈亏 | 增加年化收益、波动、最大回撤、持仓时间占比 |
| 数据 | 依赖私有 MongoDB | yfinance 或 CSV，任何人都能跑 |

## 多因子流程（6A 的最小版本）

1. **算因子**：`factors.FACTORS` 里每个因子是一个函数，输入价格数据，输出一列数值，数值越大越看好。
2. **检验**：`ic_report` 算 Rank IC（因子和未来 21 天收益的秩相关）。经验上 |IC 均值| > 0.02、|ICIR| > 0.3 才值得保留。
3. **标准化**：每天横截面 z-score，并截到 ±3，防止极端值主导。
4. **合成**：默认等权。权重只能用**样本内**数据定，样本外只看结果、不再修改。
5. **组合**：每月末选总分最高的 5 只，等权持有。

## 怎么加另外几个"A"

在 `FACTORS` 里加一个函数即可，例如：

```python
FACTORS["FA_低估值"] = lambda p: -load_pe_ratio(p)       # 基本面：市盈率越低越好
FACTORS["PA_降息周期"] = lambda p: -fred_rate_change(p)   # 政策：利率在降则看好
```

数据来源建议：财务和 13F / Form 4 用 SEC EDGAR 官方接口，宏观数据用 FRED，情绪用 VIX 或 put/call 比率。

## 常见陷阱

- **幸存者偏差**：只用今天还在交易的股票回测，会高估收益。示例 2 用行业 ETF 来减轻这个问题。
- **过拟合**：调参调到样本内很好看，样本外往往失效。
- **交易太少**：几笔交易得出的胜率和夏普比率没有统计意义。
- **复权**：一定要用复权价格（yfinance 的 `auto_adjust=True`），否则分红和拆股会制造假信号。
