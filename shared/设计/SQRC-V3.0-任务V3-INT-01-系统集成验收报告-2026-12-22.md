# SQRC V3.0 任务 V3-INT-01：统一系统集成与验收报告

日期：2026-12-22  
分支：`codex/v3-int-01-20261222`  
PR：[#172](https://github.com/uscrecycling-bit/git/pull/172)，开放且未合并  
main 基线：`8c52516087b675a91b03dd4c566f1f1966c6120e`  
集成代码验收 head：`42d31cad441069ba492c6ffec4ec285cbc2abb64`

## 1. PR #167–#171 现状

截至本报告核对时，#167–#171 全部仍开放、未合并，也没有已提交的 GitHub review。#172 汇总的是隔离候选代码，不改变这些 PR 的状态。

| PR | head | 精确 head 检查 | review |
|---|---|---|---|
| [#167 SQM 单一入口](https://github.com/uscrecycling-bit/git/pull/167) | `eb2a37b7ed8979a73a95f4934e6ab05ddd9d9ccb` | full-suite、contracts-and-tests 通过（51051235868、51051235921） | 无 |
| [#168 V3 统一核心](https://github.com/uscrecycling-bit/git/pull/168) | `6d264f27a19547e4ba826d4d8c78d4faefd4da22` | full-suite、contracts-and-tests 通过（51053999657、51053999677） | 无 |
| [#169 M01 市场环境](https://github.com/uscrecycling-bit/git/pull/169) | `11987db31142c3b1e57d4994b2014434c0e59488` | full-suite、contracts-and-tests 通过（51054903465、51054903438） | 无 |
| [#170 C01 智能估值](https://github.com/uscrecycling-bit/git/pull/170) | `d80b817f0fbb61c76e33d40d35d2b69089f62a47` | 该 head 的 GitHub Actions 被取消；PR 描述中的本地测试结果未经本次独立复核 | 无 |
| [#171 M06 主力资金](https://github.com/uscrecycling-bit/git/pull/171) | `071b1bdcfeb3d4dc282b6fe118133b4b95fce56a` | M06、full-suite、contracts-and-tests 通过（51052906687、51052906676、51052906658） | 无 |

#167/#168/#169/#171 的上述通过结果只适用于各自表列 head；不能替代 #172 的集成验收。

## 2. 架构与统一接口

- 唯一正式综合评分入口为 `quant_lab.unified_model.SQM.evaluate`。V3 `SQMFacade.evaluate` 委托该入口；scorecard、6A JSON、网站正式结论及 Discord/报告格式化读取已发布 SQM 结论和仓位，不另算综合分。
- V3 数据、十域分析及 SQM 输出采用 `DataSnapshot`、`SnapshotBundle`、`AnalysisResult`、`SQMResult` 合同。
- 十域分析由 `run_all_domains` 生成，所有域保持观察状态、`vote_weight=0.0`，未校准概率为空。
- `scripts/sixa_v2.py` 将十域对象发布在 `docs/sixa.json`。网站读取该 JSON；Discord 与完整报告读取同一文件并使用共享读取/格式化函数。
- 发布时检查日线日期与预期交易日相符、域结果非空，且 snapshot、signal_time、每条 evidence 均不得晚于目标日。过期/异常结果不会标成 current。
- M01、C01、M06 和旧模型代码保留；未验证算法不参与正式评分，旧模型未删除。

## 3. 集成测试与证据

以下三个 GitHub Actions 均在代码验收 head `42d31cad441069ba492c6ffec4ec285cbc2abb64` 上通过：

- [SEE full-suite](https://github.com/uscrecycling-bit/git/actions/runs/51058303656)
- [Research Lab contracts-and-tests](https://github.com/uscrecycling-bit/git/actions/runs/51058303552)
- [M06 flow](https://github.com/uscrecycling-bit/git/actions/runs/51058303530)

真实仓库数据测试覆盖 TSLA、NVDA、SPCX、VST、SPY、QQQ；六个 `data/kline/<symbol>.csv` 文件都存在。每个标的测试统一数据快照、十域确定性输出、来源与时间、逐快照及逐条证据的未来日期约束，再调用唯一 SQM 门面并核对兼容输出。测试也实际调用 `scripts.sixa_v2.make_snapshot(..., live=False)`，比较生产快照生成器与 SQM 门面产生的十域方向和分数。

跨消费者测试核对 SQM 正式字段和共享 JSON 域对象；网站用例检查页面会拉取 `sixa.json` 并使用其中的十域字段，Discord 与报告验证共享读取/格式化函数。此测试是生产快照生成加消费者契约验证，不是连接已部署网站或 Discord 服务的在线联机验收。

周末、NYSE 节假日、提前收市、过期正式结果，以及空域和未来日期证据均有测试。仓库数据自动化通过不代表已部署服务已经在线运行。

## 4. 安全与数据边界

- 未修改 `data/simons/weights.json` 或正式模型权重。
- 十域所有观察输出均为零票；没有启用新算法投票。
- 未开启交易、生产部署或新付费服务。
- #167–#171 保持开放，#172 未合并。

## 5. 独立复审与状态

ChatGPT 独立复审检查了 #172 六标的真实数据路径、生产快照生成、SQM 门面、兼容输出和未来证据门禁。复审指出的代码级阻塞已修复；复审明确要求依据本报告和精确 head 的完整 Actions 结果完成最终复核。

本报告先前引用的 #172 旧 Actions 编号已移除，改为上列实际通过的集成 head 运行。报告文件更新会产生新的文档提交；最终 PR head 的 GitHub Actions 需再次完成，且复审者需确认最新报告。PR 保持开放、未合并，等待最终复审。
