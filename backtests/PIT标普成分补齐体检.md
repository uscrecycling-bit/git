# PIT 标普 500 成分补齐与体检

## 结论

仓库本地缓存 `data_cache/sp500_members.csv` 与 `sp500_members_live.csv` 都停在 2026-08-18；对照本机 Alpaca SIP 价格缓存的最新交易日 2026-12-15，已落后 **83 个 Alpaca 交易日**。这会让 8 月 18 日之后的历史信号无法确认当日指数成分。

已核查可复现的更新源：`chinobing/historical_sp500_constituents` 主分支在 2026-12-15 09:42 UTC 更新；不可变源提交 `8b5ccf12d84adf4aa9af0d64c9e59757de51500e` 的历史 CSV 最新快照日期为 2026-12-15，最新截面 503 个代码。该源保留历史快照，离开指数的代码仍出现在其历史任期；不是当前 500 只成分回填历史。文件 Git blob SHA-1：`1e6b51a728fada761d9b3ee090e673a8d7f5a2bf`。更新脚本运行时还会计算文件 SHA-256 并写入数据源 manifest。

## 自动更新与闸门

- 新增 `scripts/update_sp500_members.py`：先锁定上游 commit，再下载历史快照；检查 1996 起始、日期唯一、成分数量范围、日期不晚于 Alpaca 价格面板，并计算相对真实 Alpaca 交易日历的落后数。
- 超过 5 个 Alpaca 交易日即失败，不覆盖 Release；最后一步通过 `scripts/notify_failures.py` 发 Discord 提醒。
- 每个交易日定时更新；行情数据中心成功完成后再触发一次。合格 CSV 发布到 `data-prices` Release，源 commit、CSV SHA-256、日期范围、最新市场日期和落后交易日数提交到 `data/sp500_members_manifest.json`。同步发布上游 MIT LICENSE。
- `examples/18_honest_eval.load_members()` 优先读 Release 的历史快照，首次更新前才回退到上游；支持 CSV 离线缓存。数据看门狗追踪 manifest，缺失或落后超过 5 个工作日时报警并重跑更新工作流。

## 来源限制

这是社区维护的历史重建数据，不是 S&P DJI、CRSP 或 Bloomberg 官方成员数据库。上游说明旧年份基于 Clenow 列表、后续根据 Wikipedia 更新；其自身也提醒早期历史可能不完整。该来源改善了近期覆盖和可追溯性，但不能消除所有历史成员身份错误。报告和 manifest 保留上游 commit 与文件散列以便复核。

## 发布状态

本地未覆盖 `data_cache/` 中的旧文件，也未把第三方大 CSV 提交进 Git。PR 合并后，新增 workflow 将把验证过的 2026-12-15 快照发布到 Release 并更新 manifest；在这次首次云端刷新成功前，仓库内的本地缓存仍应视为 2026-08-18 旧版，不用于该日期之后的 PIT 研究。

## 测试

- 专项测试：6 passed。
- 全仓库 Pytest：541 passed, 1 skipped（149.68 秒）。
- `py_compile` 与 `git diff --check`：通过。
- 新增 GitHub Actions 尚未在分支触发；Release 发布、Discord 告警和云端源文件体检需合并后运行确认。

## Claude 2026-12-16 复核修正（此节为有效实现口径）

- 成员历史采用双源拼接：旧源 `fja05680/sp500` 固定在 commit `a2430f2af0c79ddf0748e91de11bdeb1616ab5a7`，用至 2026-08-18；社区源 `chinobing/historical_sp500_constituents` 仅用于接缝日之后。接缝两侧必须同日且名单完全相同，否则拒绝发布。
- 新源的重复日期按原始行顺序保留最后一行；解析器不再把早年 442 只成员的历史行误判为格式错误。报告中的候选名单数量不做统一 450 下限断言。
- 新源比最新 Alpaca 交易日更晚的日期先截除，再计算新鲜度；周末/盘前快照不会导致时间差报错。
- `load_members()` 缓存或 Release 数据不可用/为空时明确抛错，不返回空名单，也不退回现行成分股造成幸存者偏差。

### 与旧源对照

| PIT 日期 | 旧源成员数 | 新源成员数 | 差异说明 |
|---|---:|---:|---|
| 2016-01 | 504 | 471 | 新源少 33；缺失例：AGN、EMC、CHK、ARNC |
| 2018-01 | 505 | 491 | 新源少 14 |
| 2020-01 | 505 | 499 | 新源少 6 |
| 2024-01 之后抽查 | — | — | 两源抽查快照完全一致 |
| 2026-08-18 接缝 | — | — | 发布前逐 ticker 精确相等校验 |

差异意味着新源单独用于较早时点会漏掉已退市成分并造成幸存者偏差；混合历史只解决本次可观测差异，不代表官方成分数据库或无误历史。

## 2026-12-17 Codex 修订状态

按 Claude 复核意见将历史期改为旧源固定快照 + 新源接缝后续期，增加真实上游重复日期片段回归测试；截除晚于 Alpaca 最新交易日的快照；`load_members()` 无有效历史数据时 fail closed，绝不回退当前名单。以上实施已完成。由于当前本地 Python 环境没有 pandas/pytest，尚未能本机执行 Pytest；请以本 PR 更新后的 GitHub Actions 结果为准。正式投票保持 0。

