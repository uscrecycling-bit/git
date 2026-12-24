# SQRC V3.0 双核心优化架构图
2026-12-24 · ChatGPT 建议稿，供 Claude 审核。以 #164 原版为基础，衔接 #206，不替换原版、不重复建设。

```mermaid
flowchart TD
  subgraph CORE["两大核心支柱"]
    direction LR
    DME["DME 数据挖掘<br/>股票行情与逐笔成交<br/>主力资金与暗池<br/>实时期权历史积累<br/>基本面与估值、宏观与另类数据<br/>数据质量、特征工程、新数据价值"] --> SSD["SSD 数据中心<br/>私库 sqrc-data"]
    AME["AME 算法挖掘<br/>数学统计、大师理论量化<br/>市场状态、资金期权联合算法<br/>机器学习与深度学习<br/>自动因子与公式发现、原创算法优化"] --> SKB["SKB 算法知识库<br/>算法、公式、实验记录"]
  end
  SSD --> E
  SKB --> E
  E["八大专业量化引擎<br/>技术分析：威科夫、EWT、温斯坦、海龟<br/>主力资金：OFI、拆单、暗池、背离<br/>顶部底部：吸筹派发、变点检测<br/>智能估值：DCF、PEG、SOTP<br/>期权：GEX、VEX、IV、OI<br/>情绪：VIX、广度、背离<br/>宏观：HMM、流动性、行业轮动<br/>风险：GARCH、CVaR、动态风控"]
  E --> A["AQMRE 数学研究引擎<br/>数学规律、原创 Alpha、算法训练优化<br/>候选模型竞争、前瞻成绩单、统计验证与概率校准<br/>1/3/5/10/20/60/120 交易日"]
  A --> G{"独立验证与晋级<br/>真实成绩、基准对照、独立审核、用户批准"}
  G -->|通过| SQM["SQM 唯一正式模型<br/>统一大盘闸门、短中线选股<br/>组合仓位、纪律止损、模拟执行"]
  G -->|未通过| O["观察或淘汰<br/>零权重、失败记录、缺陷分析、重新提出假设"]
  SQM --> SMC["SMC 统一应用中心<br/>报告、排名、数据看板、成绩单、AI Skills、授权推送"]
  O --> SEE
  SMC --> SEE["SEE 自主进化<br/>数据价值评估、算法失效监测、错误复盘<br/>新假设、冠军挑战者竞争、持续优化"]
  SEE --> DME
  SEE --> AME
  R["全局独立风控<br/>风险否决、版本回滚"] -.-> CORE
  R -.-> A
  R -.-> SQM
  classDef data fill:#e3edf9,stroke:#285b91,color:#173b62
  classDef algo fill:#e2f0e8,stroke:#28694c,color:#184b36
  classDef research fill:#eee6f8,stroke:#694696,color:#49326b
  classDef risk fill:#f7e7e5,stroke:#a3453b,color:#792d25
  class DME,SSD,E data
  class AME,SKB,SQM algo
  class A,SEE research
  class O,R risk
```

## 研发资源建议（非模型权重）
| 方向 | 比例 |
|---|---:|
| 数据挖掘 | 40% |
| 算法挖掘 | 40% |
| 数学验证与风控 | 15% |
| 应用与展示 | 5% |

## 实施约束
- 复用 SDE/SSD、SEE/AQMRE、SKB、SQM、SMC 与现有任务，不建立重复系统。先核对 #164、#165、#206 和当前实现。
- 按 #206 记录的用户方向采用前瞻成绩单；锁定预测时间、数据快照、算法版本、参数及基准，成熟后评分，不事后修改。重叠样本须处理相关性；30 笔模拟交易不自动构成晋级资格。
- 新算法均为候选，不代表已上线；零权重直至独立验证与用户批准。保留独立观察模型及历史记录。
- 期权实时历史积累优先；其他可可靠获取的数据避免重复存储，遵守授权。缺数、延迟、方向不确定显式标注。
- 不修改正式权重、交易规则、代码或工作流；不自动交易、不新增付费、不擅自重启机器人。本 PR 仅设计文档，未运行测试或验证 Mermaid 渲染。
