# 西蒙斯股票数据库（SSD）数据字典

SSD 是唯一证券数据存储。采集程序仍写入仓库现有 `data/` 结构；SEE、SQM、研究脚本和获授权 Agent 通过 `ssd.data_access` 只读访问。不复制行情、不另建证券数据库。

| 数据集 | 现有位置 | 当前维护方 | 口径和注意事项 |
| --- | --- | --- | --- |
| 日线行情 | `data/kline/`、Release `data-prices` | Alpaca 及现有行情工作流 | 逐标的 K 线和大面板是不同交付形态；需读取清单里的来源、复权和日期覆盖。 |
| **全部股票派生特征** | Release `data-prices` 的 `stock_features.parquet` | 行情数据中心工作流（`scripts/build_stock_data.py`） | 面板里全部股票（约 4400 只）近 3 年逐日：恐惧贪婪、短 / 中 / 长期趋势（DI 差 × ADX，14 / 50 / 150）、OBV 偏离、CMF20、52 周位置、相对 200 日；只用当天及以前数据。`python scripts/fetch_price_cache.py features`。 |
| **全部股票暗池卖空** | Release `data-prices` 的 `finra_short.parquet` | 暗池数据中心工作流（`scripts/build_darkpool.py`，FINRA Reg SHO 每日文件；2018 年前把各设施文件相加） | 全部股票每日场外卖空量 / 总量，向后补到 2010 年，每日增量。t 日晚上可用。`python scripts/fetch_price_cache.py finra`。 |
| **全部股票暗池成交（每周）** | Release `data-prices` 的 `darkpool_ats.parquet` | 同上（FINRA OTC Transparency 每周汇总） | 每只股票每周场外成交股数和笔数；`kind` = ATS（暗池）或 非ATS（券商内部撮合 / 做市商）。FINRA 延后 2–4 周公布，回测只能按 `available` 列（可用日）用。`python scripts/fetch_price_cache.py ats`。 |
| **全部股票 PIT 基本面** | Release `data-prices` 的 `fundamentals_pit.parquet` | 基本面与宏观长历史工作流（每周六，`scripts/build_fundamentals.py`） | SEC companyfacts，**按申报日**：净利润、盈利能力、应计质量、资产增长（年度）、EPS 季度、SUE、股数；同期重述只用首次公布。`python scripts/fetch_price_cache.py fundamentals`。 |
| **宏观长历史** | `data/macro/fred_long.csv` | 同上（`scripts/build_macro_long.py`） | FRED 2005 起：10 年 / 2 年美债、10Y−2Y、美元广义指数、VIX、高收益债利差、联邦基金利率、美联储资产、TGA、逆回购、M2；周频次日发布、M2 滞后约 4 周，回测按发布滞后对齐。 |
| 主力资金 | `data/flow/`、`data/darkpool/` | 现有资金流工作流 | 推断字段、标的和时段覆盖有限；缺失不等于 0。 |
| 期权 | `data/options_hist/`、`data/options_feat/`、`data/options_oi/` | 现有期权工作流 | 合约、历史和特征覆盖不完整；必须保留观测时间。 |
| 情绪 | `data/fear_greed/`、`data/aaii.csv`、`data/news_sent/` | 现有情绪工作流 | 来源和发布时间不同，禁止用后续发布值做时点回测。 |
| 基本面与事件 | `data/earnings_calendar.csv` 及已有源文件 | 现有数据工作流 | 先检查字段与发布时间；非时点数据不得用于历史训练。 |
| 宏观 | `data/macro/` | 现有宏观工作流 | 使用实际发布日期和修订版本，不得把当前修订值冒充历史时点值。 |
| 宏观备用源（2026-12-19） | `quant_lab/treasury.py`、`nyfed.py`、`fed_h41.py` | `load_fred` 失败时自动切换 | FRED 取不到时：DGS*/T10Y2Y、WTREGEN（TGA 周均值）← 财政部；RRPONTSYD ← 纽约联储；WALCL ← 美联储 H.4.1；DTWEXBGS ← 美联储 H.10。与 FRED 对照 2024–2026 差 ≤0.05 十亿 / 收益率与美元指数零差。BAMLH0A0HYM2（ICE 版权）、BAA10Y 等无免费官方替代，失败照旧报错、保留旧数据。 |
| French 因子 | `data/macro/ff_factors.csv` | 基本面与宏观长历史（每周六，`scripts/save_ff_factors.py`） | Kenneth French FF5 + 动量日度收益（小数），1963-07 起，官方约滞后 1–2 个月；只用于业绩归因。 |
| French 12 行业 | `data/macro/ff_industry_12.csv` | 同上 | Kenneth French 12 行业组合日度市值加权收益（小数）；缺失码 −99.99/−999 留空。 |
| SEC 交收失败 FTD | `data/macro/free_sources/sec_ftd_focus.csv`、`sec_ftd_market.csv` | 免费公共数据扩展（`scripts/free_missing_sources.py`） | 官方半个月 ZIP 的派生汇总：关注名单逐日余额 + 全市场合计。不是每日新增卖空。按 SEC 公布窗口估计 `usable_from_date`（上半月次月 1 日、下半月次月 16 日），不是精确发布时间。 |
| TSA 安检人数 | `data/macro/free_sources/tsa_checkpoint.csv` | 同上 | TSA 官方每日检查点旅客吞吐量；次日可用。观察用，0 票。 |

`python scripts/ssd_cli.py catalog` 显示发现的数据集合。`python scripts/ssd_cli.py audit` 只读核验本地日线及 `data/prices_manifest.json`。报告不修复原始值；错误必须回到对应数据源处理。价格面板实际内容仍在同一 GitHub Release，不放进 git 历史。

## 数据完整性状态

价格面板清单由 `data/prices_manifest.json` 记录文件、来源、覆盖区间、标的数量和校验和。请求到期权、资金、基本面或宏观字段但不存在时，调用方应返回明确缺失状态，不能填 0 或合成值。

## 扩容策略

现有定时发布目标保留 3,000。后续 5,000 目标应通过手动运行、先生成候选 universe 和质量报告，再完整发布。活跃资产清单天然有幸存者偏差；回测应继续使用有时点的历史成分与退市证券数据，不能用当前 5,000 名单代替。
| **暗池大单价位** | `data/darkpool/levels.csv`、`shared/暗池价位.md` | `scripts/darkpool_levels.py`（W3 面板工作流，每日） | 主力资金数据里场外大宗按 1% 价格档累加，近 60 日金额最多 3 档 = 支撑 / 阻力。观察用。 |
| **DIX 核对** | `data/dix/核对.json` | `scripts/dix_check.py`（每日） | 我们的 DIX 和 SqueezeMetrics 免费 DIX 的相关系数；不存对方数据，只做核对。 |

> **只人工核对、不接进系统**（用户 2026-12-06 定）：ChartExchange、Stockgrid 等网站的暗池页面可以免费浏览，拿来人工比对我们的暗池数据；不写爬虫、不存它们的数据、不进回测和信号。
> **Unusual Whales**（2026-12-06 用户定）同样只供人工浏览（可先用 7 天免费试用，需要再订网页版，不订 API）：历史只有约 90 天、算法不公开，不进数据库、回测和信号。
> **数据订阅决定**（2026-12-06）：期权 + 暗池的主数据订 **Alpaca Algo Trader Plus**（$99/月，SIP 全市场逐笔含场外 D 标记、OPRA 期权、1 万次/分钟）；ThetaData Options Standard 等要做 2016–2023 期权回测时再订一个月。

## 期权和暗池数据库表（Release `data-prices`，数据库看门狗每天早晚各合成一次）

| 表 | 来源 | 读法 |
|---|---|---|
| `options_daily.parquet` | `data/options_hist`（看涨 / 看跌成交、PC、ATM IV、偏度…） | `python scripts/fetch_price_cache.py options` |
| `options_feat.parquet` | `data/options_feat` | `… options_feat` |
| `flow_daily.parquet` | `data/flow`（主力资金 + 场外占比、场外大宗、大宗均价） | `… flow` |
| `darkpool_levels.parquet` | `data/darkpool/levels.csv` | `… dp_levels` |

都是长表 `date, ticker, …`，只有派生汇总。

## 六大机构持仓（Issue #454，观察，0 票）

`.github/workflows/institutional-13f.yml` 每小时增量检查；没有新申报就不下载、不提交。网页 `docs/holdings.html`。

| 文件 | 内容 |
|---|---|
| `data/institutional_13f/filings/<accession>.json` | 每份 13F 的封面、申报 / 接受时间、持仓行原值。解析失败不写入 |
| `data/institutional_13f/prices.json` | SEC FTD 文件里季度末的代码和收盘价，只用于核对金额单位和显示代码 |
| `data/institutional_13f/events.json`、`psh.json` | 13D / 13G 事件；PSH 官方资料清单和月报名单 |
| `data/institutional_13f/state.json` | 提醒记录：`baseline` 首次基线、`previewed` 只打印过、`sent` Discord 确认收下（`listed` 逐条 / `summary` 只计入汇总）；连续失败记录、最后成功日期 |
| `docs/institutional_holdings.json` | 近 9 季快照和近 8 季全部变动（任何股数变化）；`fields` 是 `rows` 的列名，市值单位美元 |

- 稳定键 = 9 位 CUSIP（已含证券类别）+ 正股 / Call / Put / 债券。类别文字只展示，因为同一 CUSIP 的写法各季会变。
- 金额单位用季末价核对（美元或千美元）；核实不了就不给市值、不判断变动。
- `compare`：`OK` 才有变动；`MISSING_PRIOR` 缺上季、`ENTITY_CHANGED` 申报主体更换、`UNIT_UNVERIFIED` 单位未核实、`INCOMPLETE` 申报没解析全。
- `REVIEW` = 像拆并股但没有复权价核实，不算加减仓。
- 期权的股数是标的股数，市值是标的市值，不是合约数、权利金或 Delta 敞口。
- `institutions[].stale`：目录、关联主体或申报没读成功，沿用上次发布的内容；`blocked` 列出的季度不参与共同操作统计，也不出提醒。`issues` 是按机构和季度列出的问题。
- `events[].status`：`VERIFIED` 机构是申报人、标的是别的公司；`PENDING` 身份没核实，每次重试，不进时间线和提醒。
- PSH 月报 `sheets[].status`：`OK` 已核实；`UNPARSED` 名单对不上，每天重试；`FAILED` 没读到，每次重试。
- 提醒重新开通时，只补报各机构最新一季里没有送达过的，合并成一条。
