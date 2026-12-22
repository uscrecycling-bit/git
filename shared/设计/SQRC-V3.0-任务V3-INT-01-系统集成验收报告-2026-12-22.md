# SQRC V3.0 任务 V3-INT-01：系统集成与验收报告

日期：2026-12-22  
集成分支：`codex/v3-int-01-20261222`  
集成 PR：[#172](https://github.com/uscrecycling-bit/git/pull/172)（开放，未合并）  
基线：`main` / `8c52516087b675a91b03dd4c566f1f1966c6120e`

## 1. PR 现状核查

| PR | 当前 head | GitHub 全量检查 | 独立 review |
|---|---|---|---|
| #167 SQM 单一入口 | `eb2a37b7ed8979a73a95f4934e6ab05ddd9d9ccb` | full-suite 与 contracts-and-tests 通过 | 无已提交 review；Claude review workflow 两次报错 |
| #168 V3 统一核心 | `6d264f27a19547e4ba826d4d8c78d4faefd4da22` | full-suite 与 contracts-and-tests 通过 | 无已提交 review；PR 评论中的“复审修复回执”是作者评论，不是 GitHub review |
| #169 M01 市场环境 | `e0d073a5f8b1353d1d56556ee18db584d8c2e950` | full-suite 与 contracts-and-tests 通过 | 无已提交 review |
| #170 C01 智能估值 | `c691e13aca7fadccbc924ef99e771f0e90baef72` | full-suite 与 contracts-and-tests 通过；独立 build 仍在运行 | 无已提交 review |
| #171 M06 主力资金 | `071b1bdcfeb3d4dc282b6fe118133b4b95fce56a` | full-suite、contracts-and-tests 与 test 通过 | 无已提交 review |

五个 PR 均未合并。#172 在 main 基线上汇总了这些 PR 的当前代码快照，不关闭或合并原 PR。

## 2. 统一架构核验

- 唯一正式评分实现是 `quant_lab.unified_model.SQM.evaluate`，gate、已验证评分与纪律层复用原实现。
- `quant_lab.v3.SQMFacade` 只委托 SQM 正式入口，并将结果映射为 V3 `SQMResult`；它不维护第二套综合评分算法。
- 十个分析域共用 `DataSnapshot`、`SnapshotBundle` 和 `AnalysisResult` 合同。观察域为零票、未校准概率为空。
- #167 的共振榜是正式结果发布点；scorecard、网站字段、Discord 和个股报告读取该发布结果，`docs/sixa.json` 保留既有字段并携带 SQM 结果。
- M01、C01 估值及 M06 保留各自研究模块和报告产物。它们不改 SQM 权重、不自动下单；相关专项模型仍是研究/观察用途。

## 3. 测试验收

#172 汇总分支已经运行仓库全量 Actions：

- [SEE regression / full-suite](https://github.com/uscrecycling-bit/git/actions/runs/51054771126)：通过。
- [Research Lab contracts-and-tests](https://github.com/uscrecycling-bit/git/actions/runs/51054770963)：通过。
- [M06 test](https://github.com/uscrecycling-bit/git/actions/runs/51054771055)：通过。

集成测试使用仓库中的 Alpaca 日线数据，覆盖 TSLA、NVDA、SPCX、VST、SPY、QQQ：读取统一快照、运行十个分析域、检查稳定复算及来源/as_of，再由唯一 SQM 门面输出正式结论并核对 sixa 兼容视图。额外检查：观察权重为零、概率不凭空生成、证据日期不晚于目标交易日、周末/节假日/提前收市和过期日线处理、报告消费者同源。

未运行生产发布、真实账户交易或付费服务。CI 通过表示代码与仓库数据的自动化验收通过，不代表已部署生产报告。

## 4. 权重、历史模型与回滚

- 未修改 `data/simons/weights.json`；权重仍冻结为价值因子正式权重。
- 观察信号保持 `vote_weight=0.0`，未提升任何未经验证算法。
- 旧模型代码、历史记录和兼容接口保留；没有删除正式模型历史或开启自动升级。

## 5. 审核状态与待办

PR #167–#171 均没有 GitHub review submission。#167 的 Claude 自动审核工作流报错；不能把 PR 评论中的自述当作独立审批。#170 的独立 build 仍在跑。

PR #172 保持开放，等待 ChatGPT 独立复查以及组件 PR 的独立审核；未自动合并。任何审核提出问题后，在原 PR/集成 PR 修复并重新运行 CI。
