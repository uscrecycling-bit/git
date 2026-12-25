# SQRC V3.1 第二阶段 — G-MATH04 V0.2.1：信息论 P0 整改与严格验证报告

- **任务编号**：SQRC V3.1 Stage 2 — G-MATH04 V0.2.1（闭环 ChatGPT 静态审查 Issue #283 评论 `8070197899` 全部 5 项 P0）
- **日期**：2026-12-25
- **独立分支**：`research/g-math04-v0.2.1-information-theory`（基于 V0.2 分支 `research/g-math04-v0.2-information-theory` 提交 `44e6037e` 切出；`main`、V0.1、V0.2 均保持不动）
- **治理常数**：`PRODUCTION_WEIGHT = 0.0`，`CALIBRATION_STATUS = "UNCALIBRATED"`，`RESEARCH_ONLY = True`，`MODULE_VERSION = "0.2.1"`
- **合规声明**：不修改 SQRC V3.0 统一框架、已封存 O02/O03/O04 或 MATH01 PR #275；不新增付费数据、不执行未经批准的历史回测、不自动交易、不合并 `main`。

---

## 1. ChatGPT 静态审查（Issue #283 评论 `8070197899`）全部 5 项 P0 逐项闭环

| P0 编号 | 审查发现的缺陷 | V0.2.1 数学与工程整改 | 回归测试验证 |
| :--- | :--- | :--- | :--- |
| **P0-1** | `_to_comparable_timestamps` 将 `datetime64[ns]` 强转 `float64` 导致纳秒精度丢失（2026 年 Unix 纳秒 $\approx 1.8 \times 10^{18} > 2^{53}$），且 `NaT` 被转为有限哨兵值 `-9223372036854775808` 绕过校验 | 全程保持 `int64` 纳秒整数比较（严禁转 `float64`），通过 `~np.isnat(dt)` 显式拦截 `NaT` 及数值 `NaN/Inf`，输出 `PIT_NAT_OR_NONFINITE_TIMESTAMP` 告警 | `test_v021_p0_1_int64_ns_precision_and_nat_rejection`：`NaT` 严格拒止；相差 1ns（`...000000001` vs `...000000002`）精确区分 |
| **P0-2** | `evaluate_factor_family_validity` 未拦截非法 `pit_policy`，且仅提供部分 PIT 参数（如仅传 `as_of`）时静默跳过 PIT 校验；缺少分组件可用时间与 `train_cutoff` | 顶部强校验 `pit_policy in ("reject","raise","filter")`；任何部分 PIT 参数立即抛出 `ValueError`（Fail-Closed 零绕过）；新增 `available_at_x`、`available_at_z`、`label_available_at` 与 `train_cutoff`，强制 `event_time <= available_at_* <= train_cutoff <= as_of` | `test_v021_p0_2_pit_fail_closed_and_per_component_availability`：非法策略、部分参数全部抛出 `ValueError`；任一组件越界即判 `PIT_LEAKAGE_REJECTED` |
| **P0-3** | `_circular_block_indices` 在非整除 `(n, b)` 下（如 `n=10, b=4`）将尾部短块与满长块互换导致索引重复与丢失（非双射）；局部条件置换回退也存在有放回抽样 | 拆分为 `n // b` 个等长满块 + 独立尾部短块 `n % b`，仅在等长满块上执行严格双射置换（局部条件置换改用 `_local_conditional_bijection`，邻域耗尽时匹配最近未使用块），并在函数末尾强制断言 `len(idx)==n` 且 `sort(idx)==0..n-1` | `test_v021_p0_3_circular_block_indices_strict_bijection`：`(10,4),(13,5),(17,6),(25,7),(100,9)` 各 50 次无条件+条件重抽样 100% 严格双射 |
| **P0-4** | 条件块均值近邻不保证持续自相关下的精确条件可交换性；缺失行删除破坏等间隔时间间距；带 `Z` 时请求 `circular_shift` 未透明披露回退机制 | `PermutationTestResult` 新增 `effective_method` 与 `missing_rows_dropped`；条件块置换恒输出 `Z_BLOCK_MEAN_CONDITIONAL_EXCHANGEABILITY_CAVEAT`；删行触发 `BROKEN_TIME_SPACING_FROM_DROPPED_MISSING_ROWS`；带 `Z` 请求 `circular_shift` 显式标记 `effective_method="conditional_block_fallback"` 及对应告警 | `test_v021_p0_4_exchangeability_caveat_missing_rows_and_shift_fallback`：全部字段与 3 项告警精确命中 |
| **P0-5** | 探索与正式晋级门槛混用；BY 最小置换分辨率未区分 rank-1 与 rank-m；不显著误判为“已证明噪声”；`VALID_SYNERGISTIC` 缺少交互信息独立置换检验 | 分离探索门槛 `exploratory_by_passed`（BY-FDR `alpha=0.05`）与正式晋级门槛 `formal_holm_001_passed`（Holm-Bonferroni `formal_holm_alpha=0.01`）；`check_permutation_resolution` 区分 rank-1 `ceil(m*H_m/alpha)-1` 与 rank-m `ceil(H_m/alpha)-1`；不显著统一判 `INSUFFICIENT_EVIDENCE`；`REDUNDANT_EXPLAINED_BY_BASELINE` 要求 `Z` 显著解释 `Y` 且 `I(X;Z)` 强、CMI 趋零；新增 `interaction_information_permutation_test` 要求 `synergy_p_value <= alpha` 方可判 `VALID_SYNERGISTIC` | `test_v021_p0_5_dual_gates_by_resolution_and_synergy_perm_semantics`：`m=6, alpha=0.05` 精确得出 Holm=119、BY rank-1=293、BY rank-m=48；双门槛、协同 $p$ 值与 `INSUFFICIENT_EVIDENCE` 语义全通过 |

---

## 2. 单元测试与反例回归结果（22/22 全通过）

执行命令：`python3 -m unittest discover -s research -p 'test_g_math04*.py' -v`
执行结果：**22/22 项全部通过（11 项 V0.1 + 6 项 V0.2 + 5 项 V0.2.1 P0 回归测试，0 失败，耗时 23.9s）**。

关键实测数值核验：
- **1 纳秒精度与 `NaT` 拦截**：`2026-12-25T10:00:00.000000002` 晚于 `...000000001` 1ns 精确检出泄漏；`np.datetime64('NaT')` 精确拦截并告警 `PIT_NAT_OR_NONFINITE_TIMESTAMP`。
- **双射不变式验证**：`(10, 4)` 等 5 组非整除样本共 500 次条件与无条件块置换 100% 满足严格双射（0 重复、0 丢失）。
- **多重检验最小置换分辨率（$m=6, \alpha=0.05, H_6=2.45$）**：
  - Holm-Bonferroni rank-1 下界：$B_{\min,\text{Holm}} = \lceil 6 / 0.05 \rceil - 1 = 119$
  - BY-FDR rank-1（最严单发现）下界：$B_{\min,\text{BY,rank1}} = \lceil 6 \times 2.45 / 0.05 \rceil - 1 = 293$
  - BY-FDR rank-$m$（最低必要）下界：$B_{\min,\text{BY,rank}m} = \lceil 2.45 / 0.05 \rceil - 1 = 48$
- **协同独立置换检验与双门槛**：乘性/符号翻转协同因子 `f_syn` 独立置换 `synergy_p_value < 0.02`，同时通过 `exploratory_by_passed = True` 与 `formal_holm_001_passed = True`；空因子 `f_null` 严格归类为 `INSUFFICIENT_EVIDENCE`。

---

## 3. SKB 归档与独立分支信息

- **SKB 归档**：`shared/skb/g_math04_v0_2_1_information_theory.json`（`schema_version: 1`，`source_text_included: false`）
- **独立分支**：`research/g-math04-v0.2.1-information-theory`（未改动 `main` / V0.1 / V0.2，未创建 PR，交 ChatGPT 复审确认 P0 全部闭环）
