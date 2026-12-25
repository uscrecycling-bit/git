# SQRC-OIE O05/O06/O07 期权波动率与关键价格引擎 V1.0

依据 `shared/设计/SQRC-V3.0-统一框架.md`（2026-12-25 读取）与 AGENTS.md 协作协议。
状态：observation，正式权重 0.0。不新增付费订阅，不新增历史回测，不自行合并。
交付后交 ChatGPT 独立审核，Codex 工程整合。与 Grok OCIM V2.3.1 预留
`ocim_interface` 字段，不修改其封存代码。

## 模块
- `quant_lab/oie/greeks.py` — BSM 价格/IV 反推（二分）/Delta/Gamma/Vega/Vanna/Charm
- `quant_lab/oie/o06_volatility.py` — IV Rank、IV Percentile、Skew、25Δ Risk Reversal、
  IV 期限结构、SVI 曲面拟合+蝶式/日历无套利检查、IV vs 20 日实际波动率、异常识别
- `quant_lab/oie/o07_key_prices.py` — 未来三个月全部到期 Max Pain、Call/Put Wall、
  OI 行权价分布、关键价格每日迁移、隐含价格区间
- `quant_lab/oie/o05_exposure.py` — GEX/VEX/DEX、Gamma Flip、Vanna/Charm、
  价格情景敞口（±1%/±2%/±5%）
- `quant_lab/oie/pipeline.py` — 每日管线：14 标的（SPX/SPY/QQQ/TSLA/NVDA/AMD/AAPL/
  MSFT/META/AMZN/GOOGL/SPCX/VST/IBIT）读链 JSON → 计算 → 按日归档 + 覆盖率报告

## 公式与单位
- IV Rank=(IV−min)/(max−min)×100；Percentile=历史中低于当前 IV 的占比×100
- RR25=IV(25Δ call)−IV(25Δ put)；Skew=IV(25Δ put)−IV(ATM)
- SVI 总方差 w(k)=a+b[ρ(k−m)+√((k−m)²+σ²)]，k=log(K/S)；蝶式条件 g(k)≥0 数值检查，
  日历条件 w 随 T 不减
- Max Pain=argmin_P Σ[max(P−K,0)·CallOI+max(K−P,0)·PutOI]×100（USD）
- 隐含区间 S·exp(±IV·√T)（未含漂移）
- GEX=Σ dealer_sign·OI·100·Gamma·S²·1%（USD/1% 现货变动）；
  DEX=Σ dealer_sign·OI·100·Delta·S（USD）；
  VEX=Σ dealer_sign·OI·100·Vanna·S·1%（USD/IV 变动 1 个百分点）

## 持仓方向假设与局限（O05 必读）
假设做市商净卖出全部 OI（dealer_sign=−1），非真实库存；逐合约真实方向未知，
GEX 符号对假设敏感。BSM 为欧式近似，美式提前行权、股息、借券成本未建模；
SPX 为欧式现金结算、其余多为美式，混用时注意。IV 缺失合约跳过并计入覆盖率，
不填零。Max Pain/Wall 仅观察，不视为必达价。原始授权数据只进私库。

## 数据与每日运行
输入 `data/options_chain/<SYM>.json`（格式见 pipeline.py docstring；Alpaca 期权链
快照 greeks/impliedVolatility/openInterest 由 fetch 层映射）。每日收盘后
`run_daily(input_dir, archive_dir)` 输出 `oie-YYYY-MM-DD.json`（含覆盖率）。
当前仓库无现成期权链落盘文件，fetch 层待 Codex 接入 Actions（Alpaca Plus 已订阅，
OPRA 实时；历史 IV 序列需逐日归档积累，IV Rank 历史不足时返回 None 不编造）。

## 验收证据
- 单元测试 11 项全过（IV 反推往返、Greeks 符号、Rank/Percentile、RV、SVI 曲面
  恢复、日历无套利、Max Pain/Wall、隐含区间、迁移、敞口/Flip/情景、管线+覆盖率）
- 合成演示链跑通全管线并出图（`reports/demo-spy-oie.png`，明确标注 synthetic，
  非真实行情，不得引用为市场数据）
