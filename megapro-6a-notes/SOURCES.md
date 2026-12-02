# 全部来源清单

整理于 2026-12-01。只列链接和我的说明，不复制原代码（原仓库都没有开源许可证）。
想要原代码，请在各仓库页面右上角点 **Fork**。

## A. Megapro 官网

| 页面 | 链接 | 内容 |
|---|---|---|
| 首页 | https://www.megapro.com/ | 自称量化投资公司，用大数据和 AI |
| 6A 投资系统 | https://www.megapro.com/6a-investment-system/ | 六因子框架介绍，无业绩、无收费 |
| 6A 数据平台 | https://www.megapro.com/6a-financial-data-platform/ | 同上，只列出六个因子名称 |
| 关于 | https://www.megapro.com/about-megapro/ | 位于密苏里州，无团队、成立年份 |
| 免责声明 | https://www.megapro.com/disclaimer/ | 仅供参考、不承担责任 |
| TMG 投资法 | https://www.megapro.com/tmg-investing/ | 主题 + 护城河 + 成长，无指标、无业绩；对应 `tmg.py` |
| 主题投资 | https://www.megapro.com/thematic-investing | 与 TMG 页内容相同 |
| 复利 | https://www.megapro.com/invest-compounding-investment/ | 1 万 × 1.06^80 的例子，假设过于理想，见笔记 5.5 |
| 联系 | https://www.megapro.com/contact-us/ | 只有表单 |
| LinkedIn | https://www.linkedin.com/company/megapro-corporation | 未细看 |

## B. Megapro GitHub（组织主页：https://github.com/Megapro-com ，共 10 个公开仓库）

| # | 仓库 | 最后更新 | 实际内容 | 本项目对应的原创模块 |
|---|---|---|---|---|
| 1 | [Technical-Analysis-Data-and-Algorithms](https://github.com/Megapro-com/Technical-Analysis-Data-and-Algorithms) | 2022-01 | RSI 回测笔记本 BLSH_Tester.ipynb | `backtest.py` `strategies.py` |
| 2 | [MoneyFlow-Analysis-Data-and-Algorithms](https://github.com/Megapro-com/MoneyFlow-Analysis-Data-and-Algorithms) | 2021-11 | SEC_Institution.py（13F）、SEC_insider.py（Form 4） | `sec_edgar.py` |
| 3 | [Event-Analysis-Data-and-Algorithms](https://github.com/Megapro-com/Event-Analysis-Data-and-Algorithms) | 2021-11 | 只有一个子模块，指向下面 C 里的月相项目 | `event_study.py` |
| 4 | [Fundamental-Analysis-Data-and-Algorithms](https://github.com/Megapro-com/Fundamental-Analysis-Data-and-Algorithms) | 2021-11 | 只有 README（免责声明） | 待做 |
| 5 | [Sentiment-Analysis-Data-and-Algorithms](https://github.com/Megapro-com/Sentiment-Analysis-Data-and-Algorithms) | 2021-11 | 只有 README | 待做 |
| 6 | [Political-Policy-Analysis-Data-and-Algorithms](https://github.com/Megapro-com/Political-Policy-Analysis-Data-and-Algorithms) | 2021-11 | 只有 README | 待做 |
| 7 | [Data-Analysis](https://github.com/Megapro-com/Data-Analysis) | 2022-07 | 相关性研究笔记本 + 一份统计学习链接清单 | `factors.ic_report` |
| 8 | [Discord-Bots](https://github.com/Megapro-com/Discord-Bots) | 2021-11 | send2Discord.py webhook 示例 | `notify.py` |
| 9 | [Broker-APIs](https://github.com/Megapro-com/Broker-APIs) | 2021-11 | 只有 README | 未做（涉及真实下单） |
| 10 | [Documentation-Guidelines](https://github.com/Megapro-com/Documentation-Guidelines) | 2024-04 | 只有 README | — |

合计：10 个仓库，5 个代码文件，其余都只有免责声明。

## C. Megapro 引用的第三方仓库

| 仓库 | 内容 |
|---|---|
| [bear-GH/Moon-Phase-Stock-Market-Analysis](https://github.com/bear-GH/Moon-Phase-Stock-Market-Analysis) | 用 ephem 算满月/新月日期，画出前后 10 天 SPX 或 VIX 的平均涨跌。没有许可证 |

## D. 第三方核实来源

| 来源 | 链接 | 用途 |
|---|---|---|
| SEC 投资顾问公开披露 | https://adviserinfo.sec.gov （搜 CRD 331099） | 查注册、资产规模、收费、违规记录 |
| FINTRX 公司页 | https://fintrx.com/firms/firm/megapro-corporation-331099 | 圣路易斯、4 名员工、私募基金管理人、按资产比例和业绩收费 |
| FINTRX 密苏里州投资顾问列表 | https://fintrx.com/firms/browse/ria/missouri?page=13 | Megapro 列为密苏里州注册投资顾问，3 名顾问代表 |
| 注意同名网站 | https://www.reviews.io/company-reviews/store/megaprofxtrading-com | megaprofxtrading.com 与 Megapro 无关，评分极低，不要混淆 |

## D2. 本仓库

| 内容 | 链接 |
|---|---|
| 笔记和代码 | https://github.com/uscrecycling-bit/git |
| 本清单 | https://github.com/uscrecycling-bit/git/blob/main/megapro-6a-notes/SOURCES.md |

## 说明

- 联系页和 LinkedIn 只从首页拿到了链接，没有打开细看。
- E 部分的股票代码对照表、公司申报列表和 FRED 是写代码时引用的接口，整理时的环境连不上，没有实际访问过。

## E. 本项目用到的官方数据接口

| 接口 | 链接 |
|---|---|
| SEC EDGAR API 说明 | https://www.sec.gov/edgar/sec-api-documentation |
| SEC 财报数据（XBRL companyfacts） | https://data.sec.gov/api/xbrl/companyfacts/CIK
| SEC 访问规则（User-Agent、每秒 10 次） | https://www.sec.gov/os/accessing-edgar-data |
| 股票代码 → CIK | https://www.sec.gov/files/company_tickers.json |
| 公司申报列表 | https://data.sec.gov/submissions/CIK##########.json |
| yfinance | https://github.com/ranaroussi/yfinance |
| FRED 宏观数据 | https://fred.stlouisfed.org |

## W3Data（Megapro 的数据展示站）
- 首页：https://w3data.io/
- 热度榜（每日，6A 数据 + 社交网络热度；含暗池资金流、期权 IV、年内涨幅）：https://www.w3data.io/stock-lists/most-popular-stocks/
- 个股 6A 仪表盘：https://www.w3data.io/data/stock-dashboard/
- 暗池 DIX 说明：https://www.w3data.io/data/darkpool-dix/
- MegaFG 恐惧贪婪：https://www.w3data.io/data/stock-megafg/
- 算法股票列表：https://www.w3data.io/megapro/algorithm-stock-lists/
- 说明：页面数据由 JavaScript 动态加载，普通抓取只能看到模板；需要用浏览器打开。没有公开下载或 API 文档。
