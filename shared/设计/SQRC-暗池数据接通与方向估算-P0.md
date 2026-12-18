# SQRC 暗池数据接通及方向估算 · P0 任务书
2026-12-18 · 用户要求先接通免费数据 · ChatGPT 提案，Claude 实施/审核。只做数据质检及研究观察，不改变正式模型。

## 已接通与缺口（实际仓库核对）
- SSD manifest: FINRA 日频 4802 只、最新 2026-12-17；FINRA ATS 周频 4158 只、最新记录周 2026-11-23；Alpaca flow 1232 只、最新 2026-12-17；暗池价位 813 只、最新 2026-12-16（各模块自身覆盖，不能等同当日全部更新）。
- quant_lab/alpaca_data.py 已有 SIP trades 和 tick rule，OFF_EXCHANGE=D 是当前代码的场外分类；必须验证 provider venue/TRF mapping，不直接等同纯 ATS。quant_lab/sip_sessions.py 有严格交易日边界；复用。
- scripts/main_force_report.py day_stats 明确只将场内成交用于大单及特大单方向；场外大宗仅计金额/均价。故已有主力净额不是暗池净额。
- scripts/darkpool_levels.py 当前按**每天场外大宗均价**将当日全部大宗金额投到一个 1% 档，而非实际逐笔价位分布；需将现有数据标为“日大宗均价聚合代理”，不能解释成真实精确价位、成本或未成交挂单；另建逐笔桶派生、保留旧接口。
- PR #104（FINRA 反向研究）、#117（W3卖空量口径）、#119（ATS/场外/卖空三联图）已经开展，复用，不重复开发。新任务只解决数据接入与方向代理的可验证性。

## 1. 免费外部核对：ChartExchange
- 公共 TSLA 网页 https://chartexchange.com/symbol/nasdaq-tsla/dark-pool/ 可读取公开汇总。2026-12-18 16:00 ET 标记的网页快照：场外成交 14,991,576 股，占页面汇总 45.19%；30日平均50.60%；交易所场内成交18,184,934股。页面顶部全盘成交量与此汇总分母不同，必须记录来源时点及口径，不强行比较。未获得逐笔方向数据。
- 官方免费网页为前一交易日部分 prints、最近3交易日部分 levels；API须订阅和认证，免费页面不代表免费 API，也不能把数据直接公开再分发。仅在获授权范围内使用公开网页研究核对；不绕登录、限额、付费墙，不建设未获许可的抓取，不将外部原始数据写公开库。如有正式免费 API/许可再实现。无访问权限或当日不完整时标缺失。
- 官方文档：https://chartexchange.com/docs/access-and-limits/；https://chartexchange.com/docs/api/v1/；https://chartexchange.com/pricing/；https://chartexchange.com/docs/stocks/dark-pool-prints/

## 2. P0：复用 Alpaca SIP（不新增订阅）
1. 使用已有 APCA Secrets；以 TSLA 1 个完整交易日做读权限探测，常规时段收盘后至少 16 分钟请求历史 SIP trades（现有）和历史 SIP quotes（新增经授权接口）；再扩到 NVDA/AMD、最后才扩到关注池。确认现有订阅、请求频率、磁盘及运行时间预算；禁止自动升级购买。不使用 IEX 充当全市场成交。
2. 官方 quotes: https://docs.alpaca.markets/us/reference/stockquotesingle-1；trades: https://docs.alpaca.markets/us/reference/stocktradesingle-1。复用分页、重试、去重、完整交易日、早收盘、报错清洗；以 SIP venue 定义核实 TRF，保留 ATS/non-ATS 不可区分的限制。原始行情只在授权临时环境处理，公开只保留许可允许的派生汇总。
3. 点时匹配：以可用事件时间为准，将每笔符合条件的场外成交与其之前可用 NBBO 匹配（asof backward，不允许 future quote）；如无法可靠获得事件时间、迟报、跨市场成交、异常/取消/更正、竞价、锁盘/交叉盘、报价过期或中间价，标 unknown。明确 quote 最大时差参数并做敏感性检验；绝不填零或强制方向。
4. 方向估算：价≥有效 ask 为买方主动代理、价≤有效 bid 为卖方主动代理；价差内部暂列 unknown（可另做 midpoint 比较研究，不混入主结果）。分离成交股数、金额、已分类覆盖率、未分类量；净主动代理=买方主动估计额−卖方主动估计额，不能称真实机构净买。做市商、内部化等因素需披露。
5. 输出建议 data/darkpool/direction_daily.csv（独立新路径，避免覆盖旧产物）：session_date,ticker,available_at,source,scope,off_volume,off_notional,estimated_buy_notional,estimated_sell_notional,unknown_notional,classified_notional_fraction,net_aggressor_estimate,quote_age_stats,trade_conditions_version,complete,quality_status。按当日来源的时间与覆盖标注；未知不记作零，缺日不发布新信号。加价带逐笔聚合，保留已成交价位属性。
6. FINRA 已有周频 ATS 与日频 short/total 继续独立核对；必须按实际发布时间可用。FINRA short ratio 不是卖出资金，不可用于方向真值。对齐交易日、会话、股数/美元分母与覆盖范围，比较同口径总量，不能盲比百分比。
7. 自动工作流由 Claude 复用原数据中心，串行预算限制、幂等写入、运行记录、质量闸门、错误提示、不发布旧数据假冒当天。先 TSLA 单日验收，再 20 日样本，扩容需不增加费用并确认性能。

## 3. 验收 / 研究
- 合成测试：quote 先后顺序、bid/ask/中间价、陈旧/异常报价、无 quote、迟报、取消/重复、交易日半日、分页不完整、缺权限、金额守恒 buy+sell+unknown=eligible notional。分类覆盖率与未分类独立输出。
- 真实试点：验证最新完整交易日和成交范围，实际响应及覆盖，产出可复核派生摘要、逐日红绿图/累计图/价档图。无法估算方向则明确 unknown，不能伪造。先标观察，不进入交易权重。
- 结合威科夫吸筹/派发只做观察；先预注册再按统一训练方案做样本外检验，不靠未来价格判定当时方向；将方向估计与未来价格反应独立记录，不宣称已证明机构身份。
- P0完成标准：真实 SIP trades+quotes 数据获取成功、带覆盖率的方向代理在指定试点自动落盘、日期及数据质量可核实、Claude 审查测试通过。此 PR 仅方案，尚未获得真实 quote 权限验证，也未启用新自动化采集。
