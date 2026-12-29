# SQRC-OCIM V3.0｜期权组合、主动方向与机构行为识别研发设计
日期：2026-12-28 ET；用户指定 **Grok Bot 为开发负责人**。ChatGPT 架构/数学/独立复核；Codex 如需工程与测试支持；Claude 维护采集、整合审核与合并；Muse 可做授权数据对照。仅研发候选，观察、0票、正式权重0.0。禁止直接改 main、替换封存 V2.3.1、改变交易规则、自动交易、新增订阅或未经另批的历史回测；禁止公开原始授权数据、真人信号及密钥。

## 1. 继承关系与任务入口
归属 SQRC-OIE O02（主）、O03/O04/O05/O06（接口），统一框架 blob b51696a4f0b953dbd00bcd7cdffe52f4183638bc。先读 AGENTS.md、shared/从这里开始.md、shared/统一训练方案.md 和最新框架。与 #279、Grok Bot 既有研发任务、PR #270 O02、#271 O05/O06/O07、#272 O04 及 O03 资金流研究去重。复用 research/option_combo_v2_3.py (blob e32ec4c7fc53df6553705850b99940a77ccd01c8) 及既有测试，不重写采集器、既有算法或旧版报告。V2.3.1 报告为44通过1跳过、verified_accuracy=N/A，非实际准确率。新版只做独立实验/影子输出。先盘点可用字段、数据日期、实际授权、开放PR、计算及授权约束，形成依赖矩阵。按模块分别设数据门：报价不足时阻断依赖报价的主动性结论；缺 OI 只阻断 O04 的开平仓/展期确认，不阻断 O02 结构识别或已具备独立证据的主动性推断。禁止未经另批的历史回测或调参。

## 2. OCIM-01 数据质量
原始逐笔字段：source, underlying/root, expiry, strike, right, multiplier, adjusted deliverable, settlement, exchange, trade_id, native_complex_id(可得时), condition, size, price, execution_ts, report_ts, received_at, trade_received_at, quote_ts, quote_received_at, bid, ask, depth(可得时), underlying_price, spot_asof, spot_received_at, IV, Greeks, greeks_asof, greeks_received_at, OI, OI_asof, OI_available_at。统一时区、交易日、整数数量、精度、合约规格、已知拆股调整；处理撤销、更正、重复、迟报。原生ID仅在验证来源语义和唯一性范围后使用；不可编造。纳秒时间戳用精确整数解析，禁止经浮点转换。现价及 Greeks 必须具有独立观测时间及可用时间，不能用期权报价时间或成交时间代替；接收时间未知只能作事件时序诊断，不能证明实时因果。stock-tied 只是条件标记，只有已验证的股票腿按股数及乘数1计算，期权腿保留其真实乘数与交割规范。撤销/更正须关联原交易，无法关联则标记未解决，不宣称完整真值。
因果报价只取成交前可得快照；1.5s 暂沿用研究上限，缺失/未来/陈旧/交叉/不可用报价阻断主动方向高置信；锁价/零宽度不能用位置系数。逐笔入库先于金额筛选，组合重建后再筛大单，防止小腿丢失。实时 provisional 与 watermark 后 finalized 区分，保存 decision_time/available_at，迟报不得倒灌历史决策。

## 3. OCIM-02/03/04 单腿与多腿重建
同标的、兼容交割/结算/乘数，按原生关联、交易条件及交易所、时间、数量比例、行权价/到期结构、净价一致性生成候选。跨期策略允许不同expiry；跨交易所匹配不能只靠时间/数量。初始窗口 0–5ms 强候选、5–100ms 普通候选、100–1000ms 需更多证据、更长须原生关联/迟报专门模型；不是交易所统一标准，按场所/数据实测校准。单合约 sweep 与多腿先分开，不能把多个真实无关成交强行配对。 
拆单例（原创虚拟）：ABC 同到期日 $100C 200张、$110C 500张、$100C 300张，同交易条件和近毫秒；若证据充分合并为500组1:1垂直价差候选，额外不相关75张保留。若不同候选重叠、原生标记缺失，不强配。比例约简使用 gcd，支持1:1、1:2、2:3、1:2:1、1:1:1:1及其他有效整数比例。三腿/六腿不是上限；无法识别的复杂腿保持 unknown。
设候选 j 需要原始成交 i 的数量比例 r_ij，组数 x_j>=0 整数；约束 sum_j |r_ij| x_j<=Q_i。图/超边匹配、整数规划或等价可验证求解，优化原生关联、成交条件、时间、比例、结构、报价证据，惩罚歧义/残缺，不以最大匹配量为唯一目的。枚举竞争候选/分数间距、残量；同一实物成交只分配一次，禁止复用，确定性平局处理或输出未知。每轮记录候选、理由、残量、分配及数据版本。方向反转不改变结构类别，但有符号风险区间 [L,U] 变为 [-U,-L]，净权利金、Delta、Gamma、Vega、Theta 和未扣费用的损益均反号；只有同时包含正反两种假设的对称联合包络不变。同毫秒不假定先后，可在水位线后识别但不得回写更早实时决策。单腿 Bid/Ask 只是主动方向线索，不是开平仓或机构身份。

## 4. OCIM-05 策略模板（+买、-卖，K递增，常规同到期及兼容交割）
|类型|正向模板|性质|
|---|---|---|
|Bull Call spread|+C(K1)-C(K2)|看多，反向Bear Call|
|Bear Put spread|+P(K2)-P(K1)|看空，反向Bull Put|
|Straddle|+C(K)+P(K)|多波动率，反向空波动率|
|Strangle|+P(K1)+C(K2)|多波动率，反向空波动率|
|Synthetic Long|+C(K)-P(K)|正Delta，反向Synthetic Short|
|Risk reversal|+C(K2)-P(K1)|方向候选，非合成股票|
|Calendar|+远期C/P-近期期权，同K同类型|跨期，动态敞口/展期候选|
|Diagonal|不同K和expiry，同类型|动态敞口|
|Ratio spread|不等数量的反向腿|非对称敞口|
|Butterfly|+C(K1)-2C(K2)+C(K3)，或Put同结构|等间距标准；不等间距broken wing|
|Iron Condor|+P(K1)-P(K2)-C(K3)+C(K4), K2<K3|区间/短波动率候选|
|Iron Butterfly|同铁鹰模板，K2=K3|区间；反向亦识别|
|Box|+C(K1)-C(K2)+P(K2)-P(K1)|到期固定支付K2-K1，融资/套利候选|
|Collar|实际持股+P-C|需要股票持仓/对应股票腿证据|
|Conversion/Reversal|股票与反向合成股票|须确认股票腿|
|其他/残缺|不满足完整结构|unknown，不硬套模板|
同到期用带符号 payoff sum_i q_i M_i max(±(S-K_i),0)-net premium 验证策略和风险边界；跨期不能直接用单到期函数，须分别定价情景。American提前行权、费用、交割调整及股票腿特别处理。策略名称不确定主动方向或账户意图。

## 5. OCIM-06 组合净价与主动方向
统一相同乘数的标准模板带符号比例 r_i，成交价 p_i，bid b_i，ask a_i：
P=sum r_i*p_i；B=sum(r_i>0) r_i*b_i + sum(r_i<0) r_i*a_i；A=sum(r_i>0) r_i*a_i + sum(r_i<0) r_i*b_i；lambda=(P-B)/(A-B)。
模板反号则 P'=-P、B'=-A、A'=-B、lambda'=1-lambda。净价可以负数（信用组合）；不能以净支付正负直接判断牛熊。不同乘数须用实际美元统一，股票腿按股数；原生有效组合报价优先，合成单腿NBBO仅代理，不保证可执行。按实际决策前报价和部分成交对齐，避免后续成交/报价污染。异常净价、价差不可用、特殊拍卖、报价冲突降级/未知。
初始研究阈值 lambda>=0.8 强买线索，0.55<lambda<0.8 偏买，0.45<=lambda<=0.55 未知，0.20<lambda<0.45 偏卖，<=0.20强卖；区间边界确定性处理，无有效报价或候选相冲突不得判确定方向。非真实概率；用带标签独立数据校准。逐候选推断、保留全部可行方向与敞口包络。
虚拟例：$100C bid19.80 ask20.20 成交20.20；$110C bid11.80 ask12.20 成交11.80，标准买低卖高模板 B=7.60 A=8.40 P=8.40 lambda=1 支持买入组合。若P=7.60则支持反向，P=8.00不明确。不用每腿Bid/Ask直接相加票数。

## 6. OCIM-07 风险与资金计算（O03/O05接口）
对主动侧带符号数量 q_i、乘数 M_i：gross=sum |q_i| M_i p_i，signed net premium=sum q_i M_i p_i（正为净支出），Delta=sum q_i M_i delta_i，DollarDelta=S*Delta，Gamma/Vega/Theta同样带符号聚合，注明合约及时间单位；Vega按1波动率百分点统一，1%标的变动二阶Gamma P&L约0.5*Gamma*(0.01*S)^2。不要把DollarDelta当现金流、最大亏损、做市商真实库存或市场买卖总账。
虚拟500组上述价差：gross=160万美元、net debit=42万美元（M=100），delta低腿0.40高腿0.25，则组合等效+7500股，假设S=100则DollarDelta=+75万美元。风险敏感度会变。反向全体符号反转；缺Greeks不填零。多候选Delta范围跨零则方向未确认，已确认近中性单列；长短波动率、融资、套利、方向、期限可以多标签。建立股价/IV/时间情景风险，不冒充账户真实目标。

## 7. OCIM-08/09 OI、开平仓、展期与对冲（O04接口）
按正确交易日、公布可得时间、合约统一键匹配次日OI；不得使用未来OI做盘中判断。O04既有公式：d=OI_t-OI_prev-N（N为已确认非交易净调整），V为对应交易量。在可行条件 |d|<=V 时双边开仓OO范围[max(0,d), floor((V+d)/2)]；双边平仓CC范围[max(0,-d),floor((V-d)/2)]。如 V=1000,d=300 则 OO=300..650，CC=0..350。单组q的双开区间[max(0,L-(V-q)),min(q,U)]；不能据日汇总证明单笔或主动一方开仓，混合开平和非交易修正必须考虑。缺OI/修正或不守恒时标未知。展期候选：同标的/类型、不同到期、合理比例、反向交易、旧OI下降新OI增加是线索，不证明同账户；有股票腿/已知持仓才可确认对应对冲结构，解除对冲同理。不得把卖Put无条件当新增多头、箱式当方向大单。
行为标签 I01多头建仓 I02空头建仓 I03多头平仓 I04空头平仓 I05长期配置 I06多头展期 I07空头展期 I08保护对冲 I09解除对冲 I10长波动率 I11短波动率 I12区间 I13套利候选 I14融资候选 I15 0DTE I16未知；标签可并存，确认/候选/未知分开。

## 8. OCIM-10/11 资金聚合与质量
每个物理成交只计算一次；区分 gross、净权利金、DollarDelta、Gamma/Vega，不混单位。按标的、时间段、DTE(0/1–7/8–30/31–90/>90)及分类聚合，看多/看空/近中性/未判互斥主桶；波动率/展期/对冲等为额外标签不重复累加。保留全量/已判/未判金额、数量、覆盖率和Delta不确定性区间。DirectionScore=100*sum_j D_j/sum_j |D_j|（D为可判订单DollarDelta，分母为0则NA），仅已判子集，必须显示覆盖及区间；不是胜率或股价预测。UW原始分类可作为授权、口径一致的对照基准，不是真值。
初始证据分100：结构数量25、原生标记/条件20、时间15、组合报价20、Greeks10、次日OI10；S90+ A80+ B65+ C50+ D<50仅研究等级。必须独立维护 structure_confidence、aggressor_confidence、position_confidence，任何硬门槛失败不得靠总分抬高；盘中OI缺失不影响已知结构，但不允许确认开平仓。分数不等同准确率或校准概率。

## 9. OCIM-12 接口与机器人成果
输出 group_id/version, leg_ids及分配数量, source, event_time/decision_time/available_at, preliminary/final, candidate_strategies, signs/ratios, link_evidence, quote_age/quality, structure/aggressor/position置信与阻断原因, raw_gross, net_premium, Greeks及包络, OI区间/asof/available_at, behavior tags, residual/unknown, data_quality。只接现有只读机器人接口，影子结果标研究未上线；输出中文摘要、DTE分布、看多/空/中性/未知规模、方向强度、证据及局限；无数据就NA。机器人学习用原创合成样例及许可派生汇总，不泄漏私库/真人数据。

## 10. 开发阶段与验收
- P0 Grok Bot：领取任务，盘点已有 O02/O03/O04、报价/成交条件/OI真实字段及数据完整性，提交差距和设计；只做可复现合成测试，不改封存原版。若缺真实报价/接收时间，阻断依赖该证据的高置信方向；次日 OI 缺失仅阻断开平仓与展期确认。结构识别与合成测试可分别推进。
- P1 Grok Bot：独立研究实现订单重建、竞争候选、模板及净报价方向、Greeks包络；Codex按需做工程/测试支持；复用已有测试与既有接口。P1实际历史数据验证/调参须先满足数据门并另获批准（新增历史回测不在此授权内）。
- P2 Grok Bot：对接O03/O04观察接口，做因果影子运行、前向登记；Claude维护现有录制与合并，ChatGPT独立审计；未审批不得上线交易或修改权重。
- 验收单测：1:1两向、比例2:3、蝶式/铁鹰/箱式、跨期、部分拆单与残腿、同毫秒无关订单、候选冲突、跨交易所误配、撤销/更正/迟报、数量守恒与幂等、报价未来/过期/锁价/交叉/边界/反号、缺Greeks、OI可得时间/守恒、不同交割乘数、含股票腿、未知与真正中性区分、聚合不重复。全仓 pytest、旧版回归及独立复现；提交实际命令、结果、失败/跳过、SHA、日期和局限。
- 真实标记验证：授权原生复杂成交/已知执行标签，比较结构精确率/召回率、主动方向准确率（分已判及全体）、未知覆盖、误拼/拆分、时延、置信校准与不确定性。UW仅同范围基线。建议积累30–60交易日不是固定充分样本；无真值不得宣称准确率。预测/Alpha另行预登记和AQMRE晋级，不能以识别覆盖率代替盈利能力。
- 研发分支建议 grok-build/ocim-v3-20261228，独立PR，Claude按仓库规范审查合并，ChatGPT先独立复查，用户批准任何正式晋级。所有阶段公开库只放通用代码、合成测试、许可派生汇总；原始数据留已授权私库。AI负责人是角色分工，需自行领取/确认，非虚构GitHub账号或已运行状态。

## 11. 实施状态（2026-12-28 独立复核更新）
- #336 已合并基础 OCIM V3 研究实现；不能重复开发，也不代表真实标签准确率已验证。
- #351 唯一拆分配对、#345 原始报价采集、#353 分离归档任务、#357 只读实盘复算仍待各自审核及数据验收。以实际 main 实现和最新 PR 为准；不替换现行录制。
- 本文仅为设计契约、修正方向反转/因果数据及模块数据门，未运行真实历史回测，正式权重0；实现与实盘验收分别审核。

## 参考
- Cboe Complex Book Process: https://www.cboe.com/document/tech-spec/document/technical-specifications/cboe-titanium-u.s.-options-complex-book-process
- Cboe Net Price: https://www.cboe.com/document/tech-spec/content/technical-specifications/cboe-titanium-u.s.-options-complex-book-process/complex-order-basics/net-price
- UW Multi-leg: https://unusualwhales.com/information/multi-leg
- 既有基准：shared/SQRC-OCIM-V2.3.1整改测试报告-2026-12-24.md；shared/SQRC-OCIM-V2.3与V2.3.1差异报告-2026-12-24.md。
