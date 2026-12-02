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

## 目录

| 文件 | 作用 |
|---|---|
| `quant_lab/data.py` | 数据加载（yfinance 或 CSV） |
| `quant_lab/indicators.py` | RSI、动量、均线、量比 |
| `quant_lab/strategies.py` | 单标的择时策略，输出 0~1 目标仓位 |
| `quant_lab/backtest.py` | 回测引擎和统计指标 |
| `quant_lab/factors.py` | 多因子：计算、IC 检验、标准化、合成、选股组合 |
| `tests/` | 9 个单元测试，包括"未来函数"检测 |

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
