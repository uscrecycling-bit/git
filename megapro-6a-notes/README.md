# Megapro 6A 投资系统 · 学习笔记

> 本目录只放链接和我自己的学习笔记，不包含 Megapro 的代码。
> 原仓库没有开源许可证，请到原地址查看。笔记整理于 2026-12-01。

## 1. 公司概况

- 官网：https://www.megapro.com/6a-investment-system/
- 公司：Megapro Corporation，密苏里州圣路易斯，州级注册投资顾问（CRD 331099）
- 业务：管理集合投资工具（私募基金），收取管理费和业绩提成
- 官网没有公布业绩、收费标准和团队成员
- 核实方法：在 https://adviserinfo.sec.gov 搜索 CRD 331099，查看 Form ADV

## 2. 6A 是什么

把股价的驱动因素拆成六类，每一类单独建数据和算法：

| 缩写 | 含义 | 原仓库 |
|---|---|---|
| FA | 基本面分析 | https://github.com/Megapro-com/Fundamental-Analysis-Data-and-Algorithms |
| TA | 技术分析 | https://github.com/Megapro-com/Technical-Analysis-Data-and-Algorithms |
| MA | 资金流分析 | https://github.com/Megapro-com/MoneyFlow-Analysis-Data-and-Algorithms |
| SA | 情绪分析 | https://github.com/Megapro-com/Sentiment-Analysis-Data-and-Algorithms |
| PA | 政策分析 | https://github.com/Megapro-com/Political-Policy-Analysis-Data-and-Algorithms |
| EA | 事件分析 | https://github.com/Megapro-com/Event-Analysis-Data-and-Algorithms |

辅助仓库：

- 协作规范：https://github.com/Megapro-com/Documentation-Guidelines
- Discord 信号推送：https://github.com/Megapro-com/Discord-Bots
- 券商下单接口：https://github.com/Megapro-com/Broker-APIs

## 3. 系统架构（从仓库推断）

```
数据采集 → MongoDB（价格表 + 各因子指标表）
        → 六个因子各自计算
        → 生成交易信号
        → 回测评估
        → Discord 推送 / 券商 API 下单
```

值得借鉴的地方：每个因子独立开发、独立测试；指标事先算好存进数据库，回测时直接读取。

## 4. 仓库实际内容（2026-12-01 查看）

9 个仓库加起来只有 4 个代码文件，其余仓库只有 README，里面是免责声明。

| 仓库 | 实际内容 |
|---|---|
| TA | 一个 RSI 回测笔记本（BLSH_Tester.ipynb） |
| MA | 两个爬虫脚本：抓 SEC 的 13F（机构持仓）和 Form 4（内部人交易） |
| EA | 只引用了别人的一个"月相与股市"分析项目（子模块） |
| Discord-Bots | 一个通过 webhook 发消息的示例 |
| FA / SA / PA / Broker-APIs / Documentation | 只有 README |

结论：这里公开的只是演示代码，不是完整的 6A 系统。

## 5. 逐个分析

### TA：RSI 低买高卖回测

- 标的 SPY，回测期 2019-01-01 到 2022-01-01
- 规则：RSI ≤ 30 时满仓买入，RSI ≥ 70 时全部卖出，只做多
- 三年只触发了 2 笔完整交易，10 万本金约赚 10.9%（我根据打印出的成交价推算）

问题：

1. **跑输买入持有**：同期一直拿着 SPY，价格约从 250 涨到 475，涨了 90% 左右。
2. **样本太少**：2 笔交易算不出有意义的胜率或夏普比率。
3. **用了未来信息**：用当日收盘价算出信号，又按同一个收盘价成交，实盘做不到。应改为次日开盘价成交。
4. **没有交易成本**：手续费和滑点都没扣。
5. **夏普比率算法不规范**：用的是每笔交易的收益，而且没有年化。应该用日收益率计算，再乘以 √252。

### MA：SEC 资金流数据

- 思路可取：13F 能看出机构持仓变化，Form 4 能看出公司高管买卖
- 实现方式不推荐：用无头 Chrome 加伪装 User-Agent 去爬 EDGAR 网页
- 更好的做法：用 SEC 官方免费接口 https://www.sec.gov/edgar/sec-api-documentation 。请求时在 User-Agent 里写明你的名字和邮箱（SEC 要求这样做），并控制在每秒 10 次请求以内。

### EA：事件分析

- 仓库里只有一个外部的"月相与股市"项目引用，没有财报、季节性或周期相关的代码
- 月相这类因子缺乏可靠的经济学依据，容易过拟合

### Discord-Bots

- 只是一个发消息和发图片的示例
- 示例代码里直接写死了一个真实的 webhook 地址。这是安全上的反面教材：密钥应该放在环境变量里，不要提交到代码库。

## 6. 我自己搭多因子模型的路线

1. **数据**：行情用 yfinance，宏观数据用 FRED，财务和资金流数据用 SEC EDGAR 官方接口
2. **每个因子算一个数值分数**：
   - FA：估值（市盈率、市净率）、盈利增速
   - TA：动量（过去 3 到 12 个月的收益）、RSI
   - MA：成交量变化、13F 机构持仓变化、内部人净买入
   - SA：VIX、看跌/看涨期权比率、新闻情绪
   - PA：利率变化方向、收益率曲线
   - EA：财报日期、季节性
3. **单独检验每个因子**：算 IC，即因子值和未来收益的相关性，没有预测力的因子删掉
4. **组合因子**：每个因子先做 z-score 标准化，先用等权合成总分，以后再优化权重
5. **严格回测**：
   - 用前进式（walk-forward）验证，或至少留出一段样本外数据
   - 次日成交，扣除手续费和滑点
   - 永远和买入持有基准比较
   - 看年化收益、最大回撤、年化夏普比率和交易次数

## 7. 待办

- [ ] 用 yfinance 重写 RSI 回测，修正上面 5 个问题
- [ ] 加上动量因子，计算 IC
- [ ] 用 EDGAR 官方接口获取 Form 4 内部人交易数据
- [ ] 多因子等权合成，并做前进式回测

---

*仅供学习，不构成投资建议。*
