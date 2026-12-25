# SQRC-OCIM V2.3.1 整改测试报告（2026-12-24）

- 分支：`research/option-combo-v2.3.1`（基于 `research/option-combo-v2.3`，基线分支未改动）
- 治理：`PRODUCTION_WEIGHT = 0.0`，`verified_accuracy = N/A`

## 测试命令与结果

```
cd research
python3 -m unittest test_option_combo_v2_1 test_option_combo_v2_3 test_option_combo_v2_3_1
```

| 测试文件 | 运行 | 通过 | 跳过 | 失败 |
| :--- | :---: | :---: | :---: | :---: |
| `test_option_combo_v2_1.py` | 14 | 14 | 0 | 0 |
| `test_option_combo_v2_3.py` | 16 | 15 | 1 | 0 |
| `test_option_combo_v2_3_1.py`（新增） | 15 | 15 | 0 | 0 |
| **合计** | **45** | **44** | **1** | **0** |

跳过项为 V2.3 的 `test_benchmark_summary_invariants_if_present`：公开仓库不含本地基准汇总文件时按设计跳过。

## 新增专项测试覆盖

1. **因果不变性**：对 `t` 时刻成交，在 `t+10ms` 至 `t+90ms` 追加未来成交，或修改未来成交的 AT 与时间，`t` 的簇大小、簇均值与成员集合都不变；窗口边界 `t−100ms` 计入、`t−101ms` 不计；因果 IV 历史不受未来记录和输入顺序影响。
2. **逐候选独立与方向反转一致性**：不同方向候选各自计算 AT、评分与敞口；候选整体反号时 `AT → 1−AT`、`P → 1−P`、区间 `[L, H] → [1−H, 1−L]`、BUY/SELL 互换、正向 Dollar Delta 反号、Dollar Delta 区间不变；报价阻断时候选 AT 保持缺失；候选判定不一致时订单为方向不明。
3. **全部候选风险包络**：包络覆盖每个候选的 Dollar Delta 区间；候选分歧时严格宽于参考候选区间；单候选时等于该候选区间；候选反号后包络不变。

## 基准复算

在 2026-12-24 的 1,579 张基准订单上分别运行 V2.3 与 V2.3.1，结果见 `shared/SQRC-OCIM-V2.3与V2.3.1差异报告-2026-12-24.md`。逐笔结果文件只保存在本地，未上传公开仓库。

所有评分均为未校准研究评分，不是真实概率或准确率。
