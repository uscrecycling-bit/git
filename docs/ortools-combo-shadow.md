# OR-Tools 组合配对影子管道（SQRC-OIE O02）

观察用，0 票，`PRODUCTION_WEIGHT = 0.0`。不构成投资建议。

统一框架：`shared/设计/SQRC-V3.0-统一框架.md`（main commit `41c8f969c673c8237c207c09299cf96ae27c1472`）。模块：O02 组合识别。现有 OCIM V3 `pair_prints` 与 8765 行为不改。

## 目的

把同一标的、短时间窗内的期权成交，用 Google OR-Tools CP-SAT 做成**集合划分**：每笔最多用一次，最大化匹配分。未入选的成交保持单腿。分不出方向写 `?`，不猜。

输入复用 OCIM-01 / OCIM V3 的腿字段：`symbol`、`underlying`、`expiry`、`strike`、`right`、`size`、`price`、`execution_ts`、`condition` / `condition_flags`（多腿码 `f g h i j l m`）、因果 `bid/ask/quote_ts`、`exchange`。

## 公式

每个时间簇（默认同标的、`max_ts-min_ts <= 1000ms`，可配）：

```
maximize  Σ_c score(c) · x_c
s.t.      对每笔成交 i： Σ_{c ∋ i} x_c  ≤ 1
          x_c ∈ {0,1}
```

候选是 2/3/4 腿、张数相等或常见比例、且 `match_structure` 能识别的结构：垂直价差、跨式/宽跨、合成/风险逆转、日历、蝶式、铁蝶、铁鹰、箱式。

`score` 以覆盖腿数为主，OPRA 多腿/价差条件码权重大，其次结构完整、张数一致、时间更近。每个簇求解上限默认 **200ms**，超时不猜划分。同等最优解不唯一时，相关腿保持 `?`。

方向（David 批准）：
- 垂直价差：买较低行权价 = BULL，买较高行权价 = BEAR
- 买 Call + 卖 Put = BULL；卖 Call + 买 Put = BEAR
- 箱式、铁蝶、铁鹰、跨式 = NEUT
- 缺因果买卖方向或结构分不清 → `?`

## 开关

默认关闭。不改 `/data`、录制、提醒、归档。

```bash
pip install -r requirements-ortools.txt
# CPython 3.15:
# pip install --pre -r requirements-ortools.txt

python scripts/ortools_combo_shadow.py --status
python scripts/ortools_combo_shadow.py --enable --day 2026-12-28
python scripts/ortools_combo_shadow.py --enable --day 2026-12-28 --ocim01 data/live_window/ocim01/2026-12-28.jsonl --window-ms 1000 --solver-ms 200
python scripts/ortools_combo_parity.py --day 2026-12-28
python scripts/ortools_combo_parity.py --day 2026-12-28 --rerun-shadow --ocim01 path/to/day.jsonl
```

或 `SQRC_ORTOOLS_SHADOW=1`。

影子输出：`data/live_window/shadow_combo/<day>.jsonl`（紧凑字段）。

## Windows / Python 3.15

| 版本 | Windows AMD64 轮子 |
|---|---|
| ortools 9.15.6755（稳定） | CPython 3.9–3.14，**无 3.15** |
| ortools 10.0.0rc1（预发布） | 含 `cp315-cp315-win_amd64` |

家用机若是 Python 3.15，用 `--pre` 装 rc1。没有轮子或导入失败时，影子脚本退出，8765 主路径不受影响。无 Windows ARM64 轮子。

## 一致性

`scripts/ortools_combo_parity.py` 用同一天录制，对比 OR-Tools 划分与现有 `pair_prints`。报告完全相同的组合数、只在一侧出现的组合、划分一致率。无授权组合真值，准确率 N/A。
