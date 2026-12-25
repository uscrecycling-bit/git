# SQRC-OIE V1.0 → V1.1 差异报告（PR #271 整改）

针对 ChatGPT 独立审核问题整改，不扩大研究范围。权重保持 0.0，
不改 OCIM V2.3.1，不新增订阅/回测。

| # | 审核问题 | V1.0 | V1.1 |
|---|---|---|---|
| 1 | Gamma Flip 持仓假设单一 | 仅 dealer 净卖全部 OI | 四种方向情景（全卖/全买/卖call买put/买call卖put）各自 GEX+Flip，`sign_scenario_analysis`；结论须带假设 |
| 2 | GEX 无期限分档 | 仅最近到期 | 0DTE/7日/30日/全覆盖累计汇总 `gex_by_expiry_bucket` |
| 3 | IV 反推边界不全 | 只查下界 | 上下无套利界全查（call<S·e^{-qT}，put<K·e^{-rT}）+搜索区间上界检查，界外返回 None 不外推 |
| 4 | SVI 单期限、现货坐标、误差口径错 | k=log(K/S)，rmse 为方差误差换算 | 远期坐标 k=log(K/F)，F=S·e^{(r-q)T}；多期限曲面 `fit_svi_surface`+日历无套利；rmse_iv 为真实 IV 拟合误差并报最大绝对误差 |
| 5 | Charm 公式含 q 时错 | q 项符号错误（有限差分差 ~0.02） | 按 dd1/dT 解析重导，q=0 与 q=0.02、call/put 有限差分误差 <1e-5，测试锁定 |
| 6 | 昨日归档/迁移/IV 历史未接通；OI 零与缺失混同 | 迁移函数有但管线不读昨日；OI=0 当缺失跳过 | `load_yesterday`+`iv_history_from_archives` 接入 run_daily；OI=0 计入、None 才算缺失，覆盖率分报 oi_zero/oi_missing |
| 7 | 异常数据无测试 | 无 | `validate_payload`：过期合约、时间戳缺失/过期、IV 越界、负 OI、无效现货/行权价；问题列表随结果归档不静默吞 |

测试：11 → 19 项全过（新增 Charm 有限差分、IV 无套利界、四情景符号、
GEX 分档、OI 零/缺失、SVI 曲面远期坐标与误差、异常校验、昨日归档与 IV 历史）。
交 ChatGPT 复审。
