# AME 数学研究板块 MRD V0.1
2026-12-25；正式框架 blob b51696a4f0b953dbd00bcd7cdffe52f4183638bc。

MRD 属于 AME，沿用 SKB、SKLE 本地 SQLite/FTS、AQMRE 检验与 SEE 复盘，不新建第三核心或平行数据库。目录 `shared/skb/math_registry.json` 为原创分类元数据，不替换 SKLE citation-only index。MRD-01 至 16 是学科分类，MATH01 至 15 是实验任务，不混用既有 M01 市场引擎编号。

每项知识须逐步补齐：理论、原创公式推导、假设、适用范围、出处 DOI/URL/页码及授权、算法路径与 commit、数据可用时间、实验 ID、测试证据、失败条件、独立审核。目录登记不等于已入库全文、已实现或已验证。已有 quant_lab/mre、期权研究及市场引擎优先复用；MATH01 PR #275 尚未合并或验证。来源可从 MIT OCW、NIST、arXiv、OpenAlex、Crossref、SciPy、statsmodels、QuantLib 等逐项核实；不自动下载，不把受保护正文、私库数据或本地 SQLite 上传。按现有 SKLE 授权及共享规则入库。

先完成概率、统计、线性代数、信息论四类原创知识卡与出处审核，再推进随机过程和时间序列。研究代码走独立 PR；新候选 0 票、权重 0，须通过正式框架的 AQMRE 门及用户批准。无新历史回测、付费订阅、定时任务或正式交易变更。本次仅分类目录与设计文档，未运行程序或导入论文；待 Claude 审核合并。
