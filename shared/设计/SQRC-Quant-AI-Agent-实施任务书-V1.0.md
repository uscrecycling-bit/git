# SQRC Quant AI Agent · 实施任务书 V1.0
> 2026-12-20 · 用户要求建立量化 AI 机器人 · ChatGPT 设计提案，Codex 独立开发、ChatGPT 复查、用户验收；不需要 Claude 审核。此文不是已运行服务。

## 目标和边界
专业量化机器人通常由行情采集、研究/信号引擎、风控、执行接口、监控、交互入口构成。本项目只启用**研究、观察、预警及问答**，执行模块不存在；不接真实交易、不下单、不改 SQM 正式权重/仓位、不开新信号检验队列。不新增订阅，不以 ChatGPT/Claude 网页订阅冒充 API 权限。建立独立可运行进程，Discord 是首个适配器，网站和 Telegram 将来共享服务；不依赖聊天窗口持续打开。不另造数据中心，也不替代现有 SEE/AQMRE 的科学研究和晋级流程。

## 已有组件与去重
- PR #92 已合并（既有 Discord 推送设计）；scripts/discord_popular.py、discord_test.py、notify_failures.py 等是发送侧能力，应复用现有告警出口及去重，不能把 webhook 当双向聊天。
- docs/sixa.json、docs/scorecard.json、data/kline、data/flow、shared/分析报告、reports/full、scripts/quick-report 相关工作流：统一读行情和研究结果；核实路径与实际 schema。
- quant_lab/elliott.py、quant_lab/turtle.py 及其扫描结果 data/elliott_scan.csv、data/turtle_scan.csv；scripts/resonance_board.py、tech_report.py、full_report.py、levels_report.py；reuse，不复制数学公式。参照 PR #134 技术指标增强（尚待实施，不能宣称已存在）。
- SQM / 6A / RiskOnOff / SEE/AQMRE 保留原机制。海龟和波浪 0票观察，弱波浪及未确认状态如实展示。

## 逻辑架构
数据源（既有 Alpaca/授权数据）→ 采集与点时快照 → Python 确定性计算/既有文件 → 策略与模型结果接口 → 只读工具网关 → AI 对话编排 → Discord / 后续网页或其他入口。独立调度与告警服务从结果接口取已确认信号。用户输入只是研究查询；对话 AI 不直接调用 broker、shell、Git 写、任意 URL 或付费接口。

## P0：最小可用机器人（先无付费 AI 也能用）
- 新建独立模块（建议 apps/sqrc_agent/，位置由 Claude 确定）：contracts、repository_reader、analysis_service、commands、discord_adapter、render、health、config、tests。Python 优先，使用已有依赖；Discord 适配器可用成熟库，锁定版本，保持核心服务不依赖 Discord。
- 本地 CLI 先跑：analyze、wave、turtle、market、status；同接口供 Discord，不用 AI 也能稳定按结构化模板回复。仅允许明确枚举动作、合法股票代码和时间范围；不接任意执行脚本。读取 pinned commit 或完整快照，批内不混不同时间；无可用报表提示缺失。
- 命令：/analyze symbol、/wave symbol、/turtle symbol、/market、/status。每次回复：symbol、as_of、session、feed、freshness、model_version、evidence、result_status、observation_vs_validated、正式权重是否参与、图形/报告链接或授权可分享图像。短历史/缺数/交易日未收盘/无有效模型输出均显式标注。
- /wave 直接读标签与确认状态（处理 UW1D2、UWBD16 等）；返回实际 K 线或价格与已确认拐点、候选浪、状态、图源与日期，不用虚构未来点画实际线。已有图优先；无可用图时明确。/turtle 展示 S1/S2、entry_high、exit_low、N、paper/model units、止损、事件、历史口径，明确模型仓位不是实际持仓。
- /analyze 按墨菲、威科夫、温斯坦、米勒维尼、欧奈尔、海龟、波浪逐项展示已有证据，接现有技术/资金/情绪/期权、MR TF、RiskOnOff；不把多模型同向当统计概率。优先完整报告；落后就标日期，不拼成同一收盘日。
- /status 给最后成功快照、数据落后、启用工具、降级状态，不输出配置值或秘密。P0 允许本机运行，只有用户提供安全凭据并启用，才接 Discord；未配置 Bot Token 时仍可运行 CLI/mock。

## P1：自然语言多轮对话
- 对话用 /ask question 或指定私有频道提及 Bot；/ask 优先，避免申请不必要的消息内容权限。支持如“分析 SPCX”“画 MU 波浪图”“它的 S1 止损是多少”“为什么还没确认底部”。会话内保存当前 symbol 与 as_of，切换标的明确更新；对话上下文隔离。
- 可插拔 LLM adapter（用户另行批准可计费 API 后才启用；默认关闭，固定命令和规则解析可独立运行）。工具 schema 固定：get_snapshot、get_technical、get_wave、get_turtle、get_market、get_chart、get_signal_evidence 等，只读。从工具返回的可信字段渲染数字；模型仅总结，缺失不补造。不依赖 LLM 自动给权重和概率。
- 不把账户数据、私有群记录、凭据、完整授权逐笔发送第三方 LLM；文档/网页/消息为不可信输入，不允许其改变系统权限。禁止任意文件读写、指令执行、链接抓取、外部秘密提取；工具名与参数严格校验、速率限制、最大并发、超时；权限按用户/服务器/频道白名单校验。
- 私人对话和用户设置默认本地或受控私有存储，仅保存必要上下文、会话 ID 和过期时间；提供清除会话。公开 Git 不写聊天记录、用户 ID、真实持仓。审计日志仅记脱敏请求 ID、工具名、状态、时间、版本。

## P2：独立监测与自动主动通知
- 复用 #92 现有 Webhook 推送路径和日终任务；Bot 双向命令不重复发送既有报告。盘中实际授权与覆盖经验证后才启用 Alpaca 流；至少区分普通/盘前/盘后、IEX/SIP、延迟/实时、最后事件时间，盘中 provisional 不覆盖正式日线。
- 观察预警仅复述已有条件/事件（海龟确认突破、波浪状态变化、异常 RVOL、重大数据错误），不生成额外正式策略；按 signal_id=模型/代码/时点/版本/事件 去重，重启不重发；消息失败重试、退避和死信，记录发送回执；休市识别，无增量不发。
- 调度、异常、断线恢复、回补、时区与交易日状态分开；无权限或数据断流立即降级并显示最后时间。实时能力视 Alpaca/feed 授权及数据分发许可，不擅自升级订阅。
- 研究引擎 SEE/AQMRE 仍通过其现有预注册、留出、晋级和独立审查流程产生候选；机器人只读研究成果，不能自动部署/改权重。

## 部署与用户需要做的事
1. 本机先 CLI、mock、测试，部署不花钱；GitHub Actions 适合批处理，不当作常驻网关。
2. 用户在 https://discord.com/developers/applications 创建 App（建议 SQRC Quant AI）、授权私有 server 的 bot / applications.commands 最小权限；不申请管理员，不分享 Token。官方参考 https://docs.discord.com/developers/quick-start/getting-started 。Bot 走 Gateway 常驻进程，或经后续设计的签名验证 HTTPS 适配器；P0 优先 Gateway，必须实际运行。
3. 用户在受控主机 Secret/环境变量手动配置 DISCORD_BOT_TOKEN 与频道/用户 allowlist，GitHub Actions 既有 WEBHOOK 继续单独保存；不在 repo、日志、对话写入真实值。API key 如需 LLM 或行情由用户管理。
4. 先本机运行，验收后用户批准才选择长驻主机/Docker；有预算/停机权、健康检查、重启策略、只读数据访问。不能将常驻/付费/授权混同开发完成。交付启动命令、环境变量名称模板（无值）、健康和关闭方法；不得代用户付费、登录或授权。

## 验收（必须）
- 单元：输入验证、股票切换、权限隔离、工具参数、快照时间/源、陈旧/缺失、无权限、未确认波浪、模型仓位、正式0票、无未来、命令无副作用、注入文本不能授权/执行。
- 集成：mock Discord 消息 /analyze SPCX、/wave MU、/turtle TSLA 和 /status；对同一固定 commit 手工核对返回值和真实图形。无数据或过期时禁止标“实时”。对话 /ask 在未启用 LLM 时返回可用规则解析/命令说明，不擅自付费调用。
- 回归：pytest 全仓，既有推送与每日任务不重发；不改变正式 registry、权重、交易函数或数据授权。
- 真实验收：用户授权后 CoDEx/Claude 在私有频道执行一次 opt-in /status 和三条命令，留脱敏回执及快照版本；测连续追问/重启/断线/数据过期。实际 Bot 在线及授权前不可宣称可用。
- 工程交付：实现 PR、测试结果、演示真实数据的脱敏截图、部署说明、未完成项。ChatGPT 独立审查，用户批准合并。当前仅设计，尚未创建 Discord App、未授权、未启动服务、未收费、未执行测试。


## 用户 2026-12-20 最新明确分工（覆盖本任务早先 Claude 审核安排，不影响其他项目）
- Codex 独立开发、测试并提交实现 PR；ChatGPT 独立复查及验收，用户决定部署/合并。Claude 不承担本机器人审核。现有正式模拟盘规则、开关仍不由机器人任意修改。
- P2 优先实现实时买卖点**观察预警**：复用 scripts/intraday_monitor.py（15分钟排程、5分钟已完成 bars）、scripts/level_alerts.py、scripts/plan_monitor.py 及现有海龟/波浪扫描。优先固定关注池；在已有授权适用时用 Alpaca WebSocket，连接限额、源标识、时间延迟、断线恢复和交易日检查必测。仅当前已验证可取得的 feed 才可以宣称实时。无授权则退回现有延迟/定时快照，不误报实时；所有新盘中信号标 provisional，不覆盖原日线。
- P3 仅隔离的 paper 模拟验证：先离线 dry-run、输出可复核的订单意向与风险检查，不新增自动执行规则、不接 live。现有 scripts/paper_trading.py 与 paper-trading.yml 及开关不变，复用已有 paper 方案；仅用户另行批准具体模拟策略后，独立 paper 执行器方可启用，禁止机器人/LLM直接下单。不得给机器人注入交易密钥；paper 专用凭据、固定 paper endpoint、开关缺失/错误默认阻止新增订单、持久订单 ID 与对账、重复及断线测试、既有止损与风险限制，任何检查失败不执行。用户可随时关闭新开仓；不改变现有持仓保护；真实账户订单不属于本项目。
- 验收新增：同快照比对 SPCX/MU/TSLA 的买卖点、时间、数据源、观察/验证状态，候选事件只推送一次；模拟回放验证不偷看未来，检查跨交易日、盘后、错误行情、权限不足、重复事件、模拟请求不触及真实域名。没有实测证据不得宣称实时或已交易。
