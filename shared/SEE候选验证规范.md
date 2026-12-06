# SEE 候选验证器（研究用途）

`simons_evolution.candidate_validation`提供可复现、分发现期与验证期的候选策略评估接口。它不训练、不修改正式权重，也不能批准升级。

## 输入

- 信号 CSV：`Date,Signal`。Signal 是收盘后确定的目标敞口，范围 0–1。
- 行情 CSV：`Date,Open`，须为授权且具备所需时点属性的数据。
- 可选参数 JSON：固定拆分比例、单边成本、检验次数、最低样本数和统计门槛。

## 运行

```bash
python -m simons_evolution.candidate_validation --signals candidate_signals.csv --prices data/kline/SPY.csv --output candidate_report.json --parameters candidate_params.json --code-commit <40位提交SHA>
```

信号在 t 日收盘观察，t+1 日开盘成交，按开盘到下一开盘收益；持仓变化每单边扣 10 bps。按时间先后切分 70% 发现期与 30% 验证期。择时基准使用发现期平均敞口，固定用于验证期；验证期基准的进出场成本也计入。报告记录输入文件 SHA-256、参数规范化哈希、代码提交和随机种子。

验证门槛同时要求：发现期与验证期超额收益为正；验证期至少 30 个观察；Newey–West 超额 t≥2、双尾 p<0.01；Deflated Sharpe 概率≥0.95。Deflated Sharpe 试验次数由预先声明的 n_trials 提供，必须覆盖实际尝试数。

无论门槛是否通过，输出均保持 `production_weight: 0` 与 `production_upgrade_allowed: false`。通过仅表示可以进入独立复查；不表示模型升级或交易建议。

## 已知边界

验证器不推断未提供的信号、不验证特征是否点时可得、不修复幸存者偏差，也不做训练。使用者需在预注册中定义策略、证券池和数据许可；发现期与验证期按时间隔离。测试仅验证执行时序、成本、快照哈希、输入校验和不可晋级约束。
