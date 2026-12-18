# SEC PIT 可用日变更：12 个月价值因子对照

观察信号，0 票；本研究不修改 `data/model_registry.json`。组合为每季度末时点标普成分股中盈利收益率前 20%，次日开盘买入，持有 12 个月后开盘退出；同池等权为基准，双边各扣 0.10%。

调仓批次：39；发现期截止 2021-01-01，按实际退出交易日隔离。

## 旧口径： filed 当日即可用
- 发现期：15 批；平均超额 +2.74%/12月；NW-t +1.03；p<0.01：否（正态近似 p=0.3033）；平均覆盖率 76.4%；平均池 376 只、前20% 76 只。
- 验证期：20 批；平均超额 +3.70%/12月；NW-t +3.63；p<0.01：是（正态近似 p=0.0003）；平均覆盖率 89.0%；平均池 443 只、前20% 89 只。

## 新口径：下一 Alpaca 交易日可用
- 发现期：15 批；平均超额 +2.68%/12月；NW-t +1.00；p<0.01：否（正态近似 p=0.3175）；平均覆盖率 76.4%；平均池 376 只、前20% 76 只。
- 验证期：20 批；平均超额 +3.70%/12月；NW-t +3.63；p<0.01：是（正态近似 p=0.0003）；平均覆盖率 89.0%；平均池 443 只、前20% 89 只。

## 验证期变化（新口径 − 旧口径）

- 批次数：+0；平均超额：+0.00%/12月；NW-t：+0.00。
- 结论是否变化：未变化（验证期仍为正且 NW-t 通过正态近似双侧 p<0.01）。

## 局限

本机缓存的历史 fundamentals 快照只有 ticker/filed/field/value，没有 SEC `accepted_at` 或 `usable_from_session`。因此新口径用申报日后的首个 Alpaca 交易日作为保守代理；正式快照应以 SEC acceptance 时间和 Alpaca 交易日历重跑。价格与历史成分股使用本机数据中心快照。报告给出对照，不据此改变已验证状态。

## Claude 2026-12-16 复核补充

- SEC collection classification now treats companyfacts 404, empty/no-event companies, unmapped CIKs, and fact accessions missing from the current CIK submissions index as separate non-transport categories. They remain visible in the report and retain the prior issuer snapshot where one exists. Only uncategorized fetch/provenance exceptions count against the 1% failure gate.
- The recorded 2026-12-13 run had 3,908 tickers, 148 without CIK, 3,760 mapped, 55 reported errors, and 186 no-event issuers. Under the prior code, `(55+186)/3760=6.4%`; after removing no-events the recorded error count is 55/3760=1.46%, still above the existing 1% threshold. This is a pre-fix upper bound, not a newly verified post-classification rate; a live collection report after these changes must confirm how many of the 55 are acquired-CIK/source mismatches versus genuine errors. If the genuine rate remains above 1%, publication stays blocked and the previous Release is preserved.
- Existing 12-month value factor PIT comparison remains attached above: discovery excess +2.74%→+2.68% and validation +3.70%→+3.70%; validation direction and significance did not change. The report is based on the local historical fundamentals cache (next-session filed-date proxy), not acceptance-timestamp-complete SEC data.

No factor weights or `model_registry.json` changes; observation, 0 votes.

