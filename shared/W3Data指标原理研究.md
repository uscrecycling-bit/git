# W3Data 指标 → 公开原理 → 我们的实现（用户 2026-12-04：“网上找原理、分析它的算法、加进模型、把没用的去掉”）

原则：只看 W3Data 公开页面，算法原理从公开资料（论文、白皮书、CNN 方法说明等）找；我们自己实现、自己检验；有效的加进模型，无效的退役。

| W3Data 栏目 | 公开原理（可查来源） | 我们的状态 | 下一步 |
|---|---|---|---|
| Fear Greed Investing（MegaFG） | CNN 恐惧贪婪：7 个指标各自“偏离均值 ÷ 平时偏离幅度”，等权 0–100（CNN 方法说明、设计者 Jason Meshnick 文章） | 自研 v2（9 分项、自身 3 年分位）已上线 `shared/恐惧贪婪.md` | v3：改 z 值标准化 + 加“避险需求”；另做大盘版对照 CNN 官方数字 |
| Darkpool DIX | SqueezeMetrics DIX：标普成分的场外卖空占比按成交额加权平均（SqueezeMetrics 白皮书） | 只有单股 FINRA 卖空占比 z（无预测力） | 用 FINRA 每日文件按标普时点成分、成交额加权算**大盘 DIX**，检验高 DIX 后 SPY 表现 |
| （常与 DIX 并列）GEX | 做市商 gamma 敞口（SqueezeMetrics 白皮书） | 单股 gamma 指标在积累 | 用 Alpaca 期权历史估算 SPY GEX，检验低 / 负 GEX 后波动 |
| McClellan 振荡器 | 涨跌家数比 19/39 日 EMA 差（McClellan 公开定义） | 5 日方向无增量；**冲洗**（站上 200 日线 ≤20%）部分有效 | 保留冲洗，振荡器只展示 |
| Top ETFs / Most Popular | 资金与关注度排行 | ETF 预警无效（已退役）；热门榜展示 | — |
| Risk On Risk Off: ROROVV | 风险偏好开关（常见做法：股债、成长/防御、高收益债/国债相对强弱 + 波动） | 未做 | 找公开原理 → 复刻 → 检验 |
| Trend Investing / TMG | 趋势跟踪（均线、动量） | 动量、技术形态检验无效；200 日线用于风控 | 只作风控 |
| 6A Investment System | FA/TA/MA/SA/PA/EA 六维 | 已有；样本外择时层拖累 | 去掉择时层，只留选股 + 风险预测 |
| Tenbagger Stocks | 高成长“十倍股”筛选 | 未做 | 低优先 |

## 已退役（不再计票，`data/model_registry.json` 标“退役”）
MartinLuk（#2/#53）、VCP（#51b）、W3ETF预警（#59）、W3广度 5 日方向、W3恐惧价值质量（#60，由价值因子取代）。

## 保留并计分
价值因子 ✅、恐慌消退 ✅、广度冲洗 🟡、大跌概率 / 波动预测 🟡、恐惧贪婪 v2（温度计，不计分）。
