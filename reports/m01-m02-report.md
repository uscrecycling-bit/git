# SQRC M01–M02 数据挖掘与机构级分析报告

- 算法版本：m01_m02_report v1.1.1；状态：observation；正式权重：0.0
- 生成时间（UTC）：2026-12-25T14:46:52.499155+00:00
- 数据来源：仓库 data/kline + data/flow（Alpaca 管线落盘）；本地副本可能落后，以 latest_date 为准
- 数据质量：文件 157，载入 157，跳过 0，最新日期 2026-12-04，过期标的 0 个
- 缺失/跳过：无；过期：无
- ⚠ 数据过期：最新 2026-12-04，最近已完成交易日 2026-12-24，滞后 14 个交易日，不得当最新行情

## M01 广度（2026-12-04）
```json
{
 "above_ma20_pct": 53.503,
 "above_ma20_coverage": 1.0,
 "above_ma50_pct": 40.764,
 "above_ma50_coverage": 1.0,
 "above_ma200_pct": 40.127,
 "above_ma200_coverage": 1.0,
 "ad_ratio": 0.405,
 "mcclellan": 0.029,
 "nh_pct": 3.185,
 "nh_coverage": 1.0,
 "nl_pct": 4.459,
 "nl_coverage": 1.0,
 "coverage": 1.0
}
```

## M02 温斯坦阶段分布
- stage1_base：16 只（20 日前 51）
- stage2_uptrend：49 只（20 日前 44）
- stage3_top：26 只（20 日前 22）
- stage4_downtrend：66 只（20 日前 40）

## 背离扫描
```json
{
 "lookback_days": 63,
 "window_start": "2026-09-08",
 "window_end": "2026-12-04",
 "index_at_high": false,
 "breadth_at_high": false,
 "index_change_pct": -4.70905426275422,
 "breadth_change_pts": -12.738853503184707,
 "bearish_divergence": false
}
```

## 信号相关性去冗余
高相关对（|r|>0.7，仅提示可能同源）：[{'pair': ['above_ma20_pct', 'above_ma50_pct'], 'r': 0.763}, {'pair': ['above_ma20_pct', 'mcclellan'], 'r': 0.783}, {'pair': ['above_ma50_pct', 'above_ma200_pct'], 'r': 0.794}]；有效样本 149，窗口 {'start': '2026-05-05', 'end': '2026-12-04'}

## 资金流异常挖掘（最新一日）
- PYPL 2026-12-04 主动净流入比 -17.33%
- FSLR 2026-12-04 主动净流入比 -10.91%
- HYG 2026-12-04 主动净流入比 -10.83%
- LRCX 2026-12-04 主动净流入比 -7.77%
- AMAT 2026-12-04 主动净流入比 -9.26%
- ITA 2026-12-04 主动净流入比 +14.09%
- BRK.B 2026-12-04 主动净流入比 +4.95%
- PG 2026-12-04 主动净流入比 +6.30%
- CAT 2026-12-04 主动净流入比 -7.22%
- XLU 2026-12-04 主动净流入比 +8.77%

图表：m01-m02-charts.png；明细：m01-m02-report.json。观察层，不构成交易指令。