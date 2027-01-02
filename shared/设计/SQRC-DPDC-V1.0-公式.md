# SQRC DPDC V1.0 公式（暗池成交方向分类，研究）

观察，0 票，`PRODUCTION_WEIGHT = 0.0`。不改正式方向规则，不改看盘，不构成投资建议。
统一框架已读 main blob `a0f1e97804b8fe4f398f73f3ffca31a8cfbbc6a3`。本模块挂在主力资金研究下，复用 DPIM（`quant_lab/dpim_resolve.py`，PR #460）的条件码、作废更新、报价索引和因果报价检查。

代码：`research/dpdc/`。对照：`shared/DPDC-V1.0-对照报告.md`。

## 记号

- \(P\) 成交价，\(B\) 买一，\(A\) 卖一，\(M=(B+A)/2\)。
- 报价必须严格早于**成交时刻**，年龄 \(\le 1500\) ms，且 \(B>0\)、\(A>B\)。锁盘、交叉、陈旧、等时、未来报价都不用于定向。
- 报告时刻的报价**不得**代替成交时刻的报价。只有报告时刻、没有成交时刻时，不给方向。
- 输出只有五类：`BUY` `SELL` `MID` `SPECIAL` `UNKNOWN`。不为了提高覆盖率而强制给方向。
- Tick 在没有前一笔不同成交价时记 `UNKNOWN`，不随机给方向。

## Lee-Ready（1991）

原文用提前约 5 秒的报价，因为当年成交回报慢。这里用成交时刻之前最近一条合格 NBBO。

\[
LR=
\begin{cases}
BUY & P>M \\
SELL & P<M \\
Tick & P=M
\end{cases}
\]

报价不合格时记 `UNKNOWN`，不改用 tick 去补。

## Tick rule

\[
Tick=
\begin{cases}
BUY & P>P^{prev} \\
SELL & P<P^{prev} \\
UNKNOWN & \text{没有更早的不同成交价}
\end{cases}
\]

\(P^{prev}\) 是同一标的、常规时段、普通条件、作废更正之外、回看窗口内最近一笔不同价格。零涨跌继续往前找。

## EMO（Ellis, Michaely, O'Hara 2000）

\[
EMO=
\begin{cases}
BUY & P=A \\
SELL & P=B \\
Tick & \text{其他}
\end{cases}
\]

价差内部和穿过报价的成交都走 tick，不看是否高于中点。

## CLNV（Chakrabarty, Li, Nguyen, Van Ness 2007）

把价差按离开中点的位置切开。卖侧边界 \(0.7B+0.3A\)，买侧边界 \(0.3B+0.7A\)。

\[
CLNV=
\begin{cases}
BUY & 0.3B+0.7A < P \le A \\
SELL & B \le P < 0.7B+0.3A \\
Tick & \text{中间 40\%、正好中点、或穿过报价}
\end{cases}
\]

## FI 全信息匹配（Jurkatis 2022）

FI 负责把成交对到报价，不负责用 tick 把剩下的单子填满。

成交量变化（卖一；买一对称）：

\[
\Delta v^{A}_{j}=
\begin{cases}
v^{A}_{j}-v^{A}_{j+1} & A_j=A_{j+1} \\
v^{A}_{j} & A_j<A_{j+1} \\
-1 & \text{其他}
\end{cases}
\]

1. 候选报价：成交时刻之前的报价。SIP 适配：只用严格早于成交的报价，不用等时报价。
2. 唯一匹配：\(P=A\) 且成交量 \(=\Delta v^{A}\)，且买一没有同样匹配 → `BUY`。买一唯一匹配 → `SELL`。
3. 两边都匹配：报价时刻更早的一侧获胜。时刻相同 → `UNKNOWN`。
4. 没有盘口足迹（暗池常见）：\(P>0.3B+0.7A\) → `BUY`；\(P<0.7B+0.3A\) → `SELL`；中间 → `MID`。
5. 原文第 5 步 tick 回退：**本版不做**。tick 单独报告。成交后最多 2 秒的报价只用来量显示数量是否减少，不当作当时的有效报价。

## BJZZ 亚分（Boehmer, Jones, Zhang, Zhang 2021）

只用于场外成交。\(Z=100\times(P \bmod 0.01)\)，\(Z\in[0,1)\)。

\[
BJZZ=
\begin{cases}
SELL & 0<Z<0.4 \\
BUY & 0.6<Z<1 \\
UNKNOWN & Z=0 \text{ 或 } 0.4\le Z\le 0.6
\end{cases}
\]

整分和半分附近不归类。这是零售价格改善规则，大额暗池整分或中点成交通常落在有效范围之外。

## BVC（Easley, López de Prado, O'Hara 2012）

BVC **不给单笔**贴方向。一分钟 bar \(\tau\) 的收盘价相对上一 bar：

\[
\Delta P_{\tau}=P_{\tau}-P_{\tau-1},\qquad
s^{buy}_{\tau}=\Phi(\Delta P_{\tau}/\sigma_{\tau}),\qquad
s^{sell}_{\tau}=1-s^{buy}_{\tau}
\]

\(\Phi\) 是标准正态 CDF。\(\sigma_{\tau}\) 只用 \(\tau\) **之前**的 bar 价差样本标准差；不足 5 个既往价差则该 bar 占比未知。买入金额 \(=\) 该 bar 成交额 \(\times s^{buy}_{\tau}\)。

## 融合

1. 取消、更正、重复、非普通条件 → `SPECIAL`。
2. 成交时刻未知（含只有迟报时刻）→ `UNKNOWN`。
3. 否则以 FI 的报价匹配为融合方向。FI 为 `MID` 时融合保持 `MID`，不改用 tick 或 BJZZ 去填方向。
4. Lee-Ready、EMO、CLNV 里若有至少两个在有效范围内给出与 FI 相反的方向 → `UNKNOWN`（冲突）。
5. BVC 只作为区间背景，不改单笔标签。
6. 证据一致档：`A` 至少两个有效方向且全部与融合相同；`B` 没有反向；`C` 多数一致或融合为 `MID`；`D` 反向不少于同向；`U` 融合为 `SPECIAL` 或 `UNKNOWN`。

## 评估

按成交时刻排序，前 70% 为样本内，其后为样本外。分别报告全部、\(\ge\$1M\)、\(\ge\$5M\)、\(\ge\$10M\)。

准确率只在有**独立**真实方向时计算，金额加权。公开 SIP 通常没有这种标签，此时只报覆盖率和一致率，并写明不是准确率。不得把“成交在买一或卖一、再按报价规则贴的标签”当作报价类算法的真值。

## 重跑

合成夹具：`python scripts/dpdc_offline.py --synthetic --out shared/DPDC-V1.0-对照报告.md`

真实 SIP（需要钥匙，只写汇总，不落逐笔）：`python scripts/dpdc_offline.py --symbol SPY --start-ns <开始纳秒> --end-ns <结束纳秒>`。免费档有 15 分钟延迟和频率限制，窗口要短。SPX 不拉。
