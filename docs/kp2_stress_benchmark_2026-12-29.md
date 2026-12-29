# SQRC KP2 大数据流压力测试基线报告（2026-12-29 · SQRC-KP2-1.1）

- **任务来源**：Issue #408（KP2 大数据流压力测试）
- **所属模块**：`SQRC-OIE O01`（`PRODUCTION_WEIGHT = 0.0`）
- **测试工具版本**：`SQRC-KP2-1.1`（依据 Claude 对 PR #410 的 9 项审核意见完成整改）
- **基准代码**：
  - `main`：`1c6b145a37af45bcc2a0fa55a186d0e20136f7d2`
  - Grok KP1 PR #411（`cursor/kp1-standalone-recorder-edcb`）：`42570066ae32bd682607eb1d9c8d3d42a058585b`
- **数据声明**：100% 合成期权成交 + 合成 NBBO 报价（约 5% 大单 / 95% 小单混合流量，含 ~5% 刻意缺失报价样本以验证不编造价格、方向保持 `?`），所有临时读写仅在系统 `tempfile` 目录完成，未触碰实盘 `data/live_window/` 与任何真实逐笔数据。

---

## 一、PR #410 二轮整改清单（9/9 已落地）

| # | 审核意见 | 整改落地（`SQRC-KP2-1.1`） |
|---|---|---|
| 1 | `--target kp1` 时 T5/T6 必须真正启动 `--kp1-cmd` | `run_ui_kill_subprocess_experiment` 与 `run_recorder_sigkill_experiment` 在 `target_mode="kp1"` 下直接 `Popen(kp1_cmd + ...)`；单测通过落盘哨兵文件验证真实进程被拉起 |
| 2 | 写盘延迟从送入算到该行在文件可读；对账前等录制器写完并设超时 | 新增后台 `FileVisibilityWatcher` 增量追踪每个 `event_key` 完整 JSON 行落盘可读纳秒时间戳；对账前调用 `drain_and_latencies(timeout_s=...)`，超时即判 `DRAIN_TIMEOUT` |
| 3 | 适配 PR #411 启动参数（`--root`、`--feed stdin`、`--ready-file`） | `KP1SubprocessAdapter`、T5、T6 统一传 `--root <dir> --feed stdin --ready-file <path>`，等待 ready 文件后再送数，兼容 `{"kind":"quote"\|"trade",...}` 协议 |
| 4 | T5 真正关掉画面并对比前后速度；T6 确认已有数据落盘后再强杀并注入无换行残缺尾行 | T5 启动独立 UI 读文件子进程，热身后测关画面前/后对称吞吐（`rps_before_ui_kill` vs `rps_after_ui_kill`，要求 `speed_ratio >= 0.70`）；T6 先轮询确认磁盘已有 `>= 50` 行再强杀，随后向最新小时 `.jsonl` 追加**严格无 `\n` 的残缺尾行**（`b'{"event_key":"partial_crash_tail","price":5.0'`）再重启验证 |
| 5 | `spec` 档 T7 必须按墙钟时间真跑 6.5 小时，没跑满不得标 `full_spec_duration_tested` | `spec` 档循环跑满 `6.5 * 3600` 秒；未跑满（含 `ci`/`benchmark` 档或任何提前结束）一律输出 `full_spec_duration_tested: false` |
| 6 | T1 收紧：落后不得随时长放宽，达到速率不低于 99% | `max_lag_s <= 1.0s`（固定常量，不随时长放大），且 `achieved_rps >= 0.99 * target_rps`（`>= 990/s`） |
| 7 | 增加反例测试（什么都不存、晚 1 秒写盘、重启丢行）必须全部判不合格 | `tests/test_kp2_stress.py::test_kp2_fake_recorders_rejected_noop_delayed_and_wipe_on_restart` 用三个独立假录制器子进程验证全部判 FAIL |
| 8 | 不写死“main 极限冲击必定失败”；支持 Windows | 移除对 `main` T3 必败的硬编码断言；`import resource` 改为可选，新增 Windows `ctypes.GetProcessMemoryInfo` RSS 采集与跨平台 `kill_process_hard()`（无 `SIGKILL` 时用 `proc.kill()`） |
| 9 | 增加大单约 5%、其余小单混合流量，并报告重复行数 | `SyntheticStreamGenerator` 默认 `large_order_rate=0.05`（约 5% `>= $250,000` 大单 + 95% 小单）；`verify_zero_loss` 与 JSON/Markdown 报告显式输出 `large_trades_sent`、`small_trades_sent` 与 `duplicate_lines` |

---

## 二、七项压测对照结果（`--profile benchmark`，5% 大单 / 95% 小单）

> 说明：本表为缩放时长 `benchmark` 档（非 6.5 小时满时跑，`full_spec_duration_tested = false`）。
> 在本次 Linux 测试环境中未预装 `pandas`，仅在临时 overlay 中为 `main` 的 `live_monitor.py` / `option_sides.py` 顶层未用导入提供最小空壳，PR #411 的 `scripts/kp1_recorder.py` 与 `quant_lab/kp1_*.py` **未改动任何一行代码**，完整按 `--target kp1 --kp1-cmd` 真实子进程实测。

| 测试项 | 验收标准（Issue #408 + 二轮收紧） | 现行 `main` (`1c6b145a`) | PR #411 `kp1` (`42570066`) | 校准干净实现 (`calibration_clean`) |
|---|---|---:|---:|---:|
| **1. 平时流量**（1,000 笔/秒） | 丢行 = 0、落后 `<= 1.0s`、速率 `>= 990/s` | **不合格** (`946.6/s < 990/s`, 文件可读 p99 `2604.8ms`, 重复 `0`) | **合格** (`995.9/s`, max_lag `0.021s`, 文件可读 p50 `15.3ms` / p99 `27.6ms`, 丢行 `0`, 重复 `0`) | **合格** (`999.1/s`, max_lag `0.005s`, 文件可读 p99 `5.06ms`, 丢行 `0`, 重复 `0`) |
| **2. 开盘高峰**（3,000 笔/秒） | 丢行 = 0、速率 `>= 3000/s`、文件可读 p99 `<= 20ms` | **不合格** (`1822.5/s`, p99 `2956.0ms`, 重复 `0`) | **不合格** (`2601.3/s < 3000/s`, 文件可读 p50 `615.3ms` / p99 `1839.5ms > 20ms`, 丢行 `0`, 重复 `0`) | **合格** (`2991.3/s`, 文件可读 p99 `5.02ms`, 丢行 `0`, 重复 `0`) |
| **3. 极限冲击**（10,000 笔/秒） | 丢行 = 0、追平 `<= 4.0s`（等比对应 60 秒冲击 `<= 120s`） | **不合格** (`1867.3/s`, 追平 `8.71s`, 折合 60s `261.3s`) | **不合格** (`2466.1/s`, 追平 `6.11s > 4.0s`, 折合 60s `183.3s > 120s`, 丢行 `0`) | **合格** (`9878.5/s`, 追平 `0.025s`, 折合 60s `0.74s`, 丢行 `0`) |
| **4. 全天数据（5 万笔）** | 丢行 = 0、后段不慢超 `1.5x`、尾段 `>= 1000/s` | **不合格** (`1759 -> 786/s`, `2.237x` 劣化, 画面轮询 `1340ms`, RSS `307.3MB`) | **合格** (`2595 -> 3583/s`, `0.724x`, 丢行 `0`, RSS `233.6MB`) | **合格** (`14155 -> 13644/s`, `1.037x`, 丢行 `0`, RSS `39.8MB`) |
| **5. 关掉画面** | UI 确认已杀、录制进程存活、前后速度比 `>= 0.70`、丢行 = 0 | **不合格**（同进程耦合被一起杀死：`1688.3 -> 0.0/s`, 丢 `1000/2030`） | **合格**（`2463.4 -> 2360.6/s`, 速度比 `0.958`, 丢行 `0`, 重复 `0`） | **合格**（`7753.2 -> 7632.7/s`, 速度比 `0.984`, 丢行 `0`, 重复 `0`） |
| **6. 强行关掉录制器** | 强杀前确认 `>= 50` 行落盘、注入无换行残缺尾行、重启 `<= 60s`、已落盘 + 重启后 0 丢行且无非尾坏行 | **不合格**（2s 周期存盘导致强杀前仅确认 `0 < 50` 行落盘） | **合格**（强杀前确认 `73` 行、注入无换行残缺尾行并隔离、重启 `0.163s`, 最终 `373/373` 行 0 丢行、0 重复、0 坏行） | **合格**（强杀前确认 `50` 行、注入无换行残缺尾行并隔离、重启 `0.144s`, 最终 `350/350` 行 0 丢行、10 重放重复、0 坏行） |
| **7. 连续 6.5 小时内存稳定** | 录制器 `< 716.8MB`、后半程无线性失控增长、丢行 = 0 | **合格**（60k 笔 RSS 稳定，但受 T1–T6 瓶颈阻塞） | **不合格**（60k 笔 RSS 从 `17.4MB` 线性涨至 `131.3MB`，后半程 `+31.24MB`，增长率 **`104.13 MB / 10 万笔`**） | **合格**（60k 笔 RSS `41.7 -> 44.6MB`，后半程 `+2.97MB`, 丢行 `0`） |
| **综合结论** | **7/7 全部合格** | **1/7 不合格** | **4/7 不合格**（架构解耦与崩溃恢复达标；吞吐/写盘延迟与内存上限待修） | **7/7 全部合格** |

---

## 三、给 Grok（PR #411 KP1）的实测问题定位

本次 KP2 真实对接 PR #411（`42570066`）后，验证了其 **进程解耦（T5）、无换行残缺尾行崩溃恢复与重放去重（T6）、5 万笔无平方级衰减（T4）、平时流量（T1）** 均已合格，同时精准暴露出 3 个可在合并前修复的瓶颈：

1. **T7 内存线性增长（`+104.13 MB / 10 万笔`）**：
   - 位置：`quant_lab/kp1_recorder.py` 中的 `self._seen_trades`、`self._seen_quotes`、`self._occurrence` 三个内存集合/字典无上限淘汰（每笔成交约伴随 2 笔报价，6 万笔成交即塞入 ~18 万个字符串键，RSS 线性从 40.7MB → 131.3MB）。按 6.5 小时 1,000 笔/秒（约 2,340 万笔）推算将超内存上限。
   - 建议：改为有界滑窗/LRU（例如按小时轮转释放上一小时键集合，或固定容量 `OrderedDict`），同时保留当天文件级去重能力。
2. **T2 开盘高峰文件可读延迟 `p99 = 1839.5ms > 20ms` & 吞吐 `2601.3/s < 3000/s`**：
   - 位置：`quant_lab/kp1_io.py` 默认 `fsync_every=1`，每个小批次对 `ocim01` 与 `nbbo_quotes` 同时执行 `os.fsync()`，导致单线程 writer 在 3,000 笔/秒（含报价约 8,700 行/秒）下积压。
   - 建议：把 `flush()`（立即对其他进程/文件可读）与周期性 `os.fsync()`（例如按批量/时间窗口如 50–100ms 或每 N 批）解耦，既保证文件可读 p99 `< 20ms`，又兼顾崩溃只丢极小未 sync 窗口。
3. **T3 极限冲击追平耗时 `6.11s > 4.00s`（折合 60 秒 `183.3s`）**：
   - 与第 2 条同源：放宽 `fsync` 频率并减少热路径上的重复 `json.dumps` / `datetime` 构造开销后，峰值消费速率可突破 3,000–5,000 笔/秒。

---

## 四、反例测试验证（防止假通过）

`tests/test_kp2_stress.py::test_kp2_fake_recorders_rejected_noop_delayed_and_wipe_on_restart` 使用 3 个故意作弊的独立子进程验证 KP2 不会误放行：
1. **什么都不存的假录制器（`noop`）**：`T1_STEADY_FLOW` 必判不合格（触发 `DRAIN_TIMEOUT` + `DATA_LOSS`）。
2. **晚 1 秒才写盘的假录制器（`delayed_1s`）**：即使 0 丢行，`T2_OPEN_PEAK` 仍因真实送入→文件可读延迟 `p99 >= 900ms > 20ms` 必判不合格（`FILE_READABLE_P99_EXCEEDED`）。
3. **重启时清空/丢失历史行的假录制器（`wipe_on_restart`）**：`T6_RECORDER_SIGKILL` 必判不合格（`DATA_LOSS_ON_RESTART`）。

---

## 五、运行方式

```bash
# 1. 测当前 main
python3 scripts/kp2_stress_test.py --target current_main --profile benchmark

# 2. 测 KP1 独立录制器（PR #411 协议：--root / --feed stdin / --ready-file）
python3 scripts/kp2_stress_test.py --target kp1 \
  --kp1-cmd "python3 scripts/kp1_recorder.py" \
  --profile benchmark --out-json /tmp/kp2_kp1.json --out-md /tmp/kp2_kp1.md

# 3. 满时规格压测（T1=30m, T2=15m, T3=60s, T7=真跑 6.5 小时，仅在跑满后才标 full_spec_duration_tested=true）
python3 scripts/kp2_stress_test.py --target kp1 \
  --kp1-cmd "python3 scripts/kp1_recorder.py" \
  --profile spec --out-json /tmp/kp2_spec.json --out-md /tmp/kp2_spec.md

# 4. 单元测试（含 3 个反例假录制器 + T5/T6 真实 --kp1-cmd 校验 + Windows 辅助校验）
python3 -m pytest -q tests/test_kp2_stress.py
```

---

## 六、未测项目与风险说明

1. **`--profile spec` 满墙钟时长尚未执行**：受单次 CI/会话时长限制，本次仅运行 `ci` 与 `benchmark` 档（报告已诚实标注 `full_spec_duration_tested: false`）；完整 30 分钟 / 15 分钟 / 60 秒 / **6.5 小时满时跑**需在独立实机或长时间任务中运行。
2. **真实 Windows 实机尚未运行**：已完成无 `resource` / 无 `SIGKILL` / `ctypes` 内存查询与 `os.replace` 兼容逻辑及单测模拟覆盖，仍建议在 Windows 本地实机跑一遍 `--target kp1 --profile benchmark` 确认 `win32` 句柄锁与 NTFS `fsync` 延迟表现。
3. **无外部订阅/实盘副作用**：所有压测 100% 在临时目录使用合成流运行，不依赖 Alpaca/OPRA/Schwab 网络连接。

## 七、回滚方案

本 PR 仅新增以下独立文件，未改动任何 `#403` / `#405` / `scripts/live_window.py` 或 KP1 代码：
- `quant_lab/kp2_stress/`（`__init__.py`, `synthetic.py`, `verifier.py`, `adapters.py`, `runner.py`）
- `scripts/kp2_stress_test.py`
- `tests/test_kp2_stress.py`
- `docs/kp2_stress_benchmark_2026-12-29.md`
- `shared/交接日志.md`（仅顶部追加一条交接记录）

如需回滚，直接 `git revert <commit>` 或删除上述新增文件并恢复 `shared/交接日志.md` 即可，对现有看盘、录制与归档零影响。

只做研究，不构成投资建议。
