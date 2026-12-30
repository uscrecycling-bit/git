# Alpaca 数据能不能给别人看（#426 任务 2）

- 作者：Muse，2026-12-29。任务单：Issue #426。只查官方条款；查不到写「没查到」，不推测。
- 读到的 main commit：`ef7a575af2ac98045e8ef1c33fa987dd9f0eba23`。
- 本文不是法律意见。条款会改，真正要分享前应再核对当时版本，必要时拿 Alpaca 书面同意。
- 范围：实时期权（OPRA）与股票（SIP）数据。只做研究，不构成投资建议。

## 一句话结论

**按现在的个人订阅，不能给别人看。** 三种问法逐条答：

| 做法 | 结论 | 依据（下节编号） |
|---|---|---|
| 让别人看你的屏幕（当面/投屏/远程看盘画面） | 条款只许本人个人使用、不得把数据提供给任何人；「当面看一眼」的例外**没查到**。按条款字面：不许。 | 依据 2、3、4、5 |
| 发 Discord 截图（含大单表、报价、成交截图） | 不许，除非先拿到 Alpaca 明示书面同意。截图属于复制/发布/公开展示。 | 依据 1、2 |
| 开网页给别人用（自己的看盘页对外开放，哪怕免费、哪怕只给几个人） | 不许。官方支持页一句话：不能再分发 Alpaca API 数据。对外应用另有 30 天书面通知程序，但通知不等于同意，更不等于拿到交易所再分发许可。 | 依据 1、2、3、4、5 |

## 依据（官方链接＋原文位置）

### 依据 1：Alpaca 官方支持页（再分发）

- 链接：https://alpaca.markets/support/redistribute-alpaca-api
- 原文位置：页面正文唯一一句。原文要点：「Unfortunately, you cannot redistribute Alpaca API data.」（不能再分发 Alpaca API 数据。）
- 适用：通过 API 拿到的全部行情数据（股票＋期权），不分付费档位。

### 依据 2：Alpaca Terms and Conditions（个人非商业＋禁止发布）

- 链接：https://files.alpaca.markets/disclosures/library/TermsAndConditions.pdf
- 原文位置一：「Personal and Non-Commercial Usage」节。原文要点：服务与内容只能用于本人个人、非商业目的；想作其他用途（包括商业用途，或通过自己的应用让别人使用，条款称 "User Application"），须提前 30 天书面通知 Alpaca，Alpaca 可限制或完全禁止该应用连接。
- 原文位置二：「Content」节末段。原文要点：内容仅供个人、非商业访问与使用；未经 Alpaca 明示事先书面同意，不得把服务或内容的任何部分复制、再发布、上传、张贴、公开展示、传输或分发到其他电脑、服务器、网站或其他媒介用于发布、分发或商业活动。
- 原文位置三：「General」节：Content 明确包括行情数据（报价与成交信息）；「Data Plans」段：选付费数据档即同意 NASDAQ OMX Global Subscriber Agreement 与 AGREEMENT FOR MARKET DATA DISPLAY SERVICES（适用部分）。
- 对三问的对应：Discord 截图＝张贴/公开展示（位置二）；开网页＝User Application（位置一）＋分发到网站（位置二）；给别人看屏幕＝超出「本人个人使用」（位置一）。

### 依据 3：Alpaca Customer Agreement 第 30 条（行情数据使用）

- 链接：https://files.alpaca.markets/disclosures/library/AcctAppMarginAndCustAgmt.pdf （版本 V26.2026.07，查阅日 2026-12-29）
- 原文位置：第 30 条 "Use of Market Data and Waiver or Limitation of Liability"，第 16 页。原文要点：同意不以任何方式复制、分发、出售或商业利用行情数据，除非有 Alpaca 书面同意；NASDAQ OMX 与 NYSE 两份订阅协议以引用方式并入本协议，非专业人士定义以那两份为准。

### 依据 4：OPRA Electronic Subscriber Agreement（期权数据）

- 链接：https://cdn.opraplan.com/documents/OPRA_Electronic_Subscriber_Agreement.pdf （OPRA 官方模板，Attachment B-1）
- 原文位置：第 2 段。原文要点：OPRA 数据只能供本人业务或个人使用，不得转传或以其他方式提供给任何人（自己员工且在供应商管控设备上的除外）；非专业订阅者只能用于 Addendum 所列的个人投资活动（本人、直系亲属、合格信托的个人投资，不得用于任何贸易、生意、职业或其他商业活动，见 Addendum 第 1(b) 条）。
- 说明：这是 OPRA 官方模板文本，供应商名处为占位符；与 Alpaca 签的实际版本应以开户/订阅时同意的那份为准，核心第 2 段为 OPRA 标准条款。Alpaca 侧是否另有 OPRA 专用签署页：**没查到**公开链接。

### 依据 5：股票数据两份订阅协议（NASDAQ / NYSE）

- NYSE：https://www.nyse.com/publicdocs/ctaplan/notifications/trader-update/Exhibit_B_Metered_Usage_Addendum_and_Non-Professional_Subscriber_Electronic.pdf
  - 原文位置：Section 1 第 5 条 "PERMITTED USE"——订阅者不得把 Market Data 提供给任何其他人或机构；Section 2 第 11 条——非专业订阅者只能为本人个人、非业务用途接收数据。
- NASDAQ OMX Global Subscriber Agreement：Alpaca 协议以引用方式并入，但 Alpaca 官网公开链接**没查到**；公开可查的同名协议文本（其他分发商版本）第 1 条 "USE OF DATA" 要点：不得出售、出租、提供或允许他人访问 Information；非专业订阅者仅限个人使用。此条链接非 NASDAQ 官方域名，仅作对照，不作主要依据：https://www.investorsedge.cibc.com/content/dam/ie-public-assets/pdfs/legal/20v2-en.pdf

## 容易误解的三点

1. **付了 Algo Trader Plus（$99/月）不等于买了分享权。** 付费档买的是本人实时数据权限（SIP＋OPRA）；依据 1 的禁止再分发不分档位，依据 2、3 的个人使用限制同样适用。
2. **30 天书面通知不等于同意。** 依据 2 位置一只是程序要求，Alpaca 保留限制或禁止连接的权利；且交易所侧（OPRA/NASDAQ/NYSE）的「不得提供给任何人」是另一层，Alpaca 点头也不自动解除交易所条款，需要再分发许可。
3. **免费、只给朋友、不收费，不改变结论。** 上述条款禁的是「提供给别人」这个行为本身，没有写免费或小范围例外；这类例外**没查到**。

## 没查到（不推测）

- 当面让家人/朋友看一眼屏幕的明示例外：没查到。OPRA Addendum 提到直系亲属的个人投资活动，但第 2 段同时禁止把数据提供给任何人，两者如何衔接没查到官方解释。
- 延迟数据（如 15 分钟延迟）是否可分享：Alpaca 条款与支持页没查到延迟例外。
- 衍生汇总（如只发自己算的大单方向统计、不带原始报价成交）是否可分享：官方条款没查到明文；论坛帖子不算条款，不作依据。要发这类内容，建议先拿 Alpaca 书面回复。
- 截图里完全不含行情数字、只有自己写的文字结论：没查到专门规定；但只要图里有报价、成交、张数、金额，即落入依据 2 的复制/发布范围。

## 若真要对外分享，合规路径（只列方向，不报价）

1. 先书面问 Alpaca：说明用途（Discord 截图 / 网页 / 人数 / 是否收费），拿明示书面同意；User Application 另走 30 天通知。
2. 交易所再分发许可（OPRA、NASDAQ、NYSE 各自的 redistributor 安排）通常要单独签，Alpaca 的 Broker API 是另一条产品线，与个人订阅不同。
3. 在拿到书面同意前：看盘画面只给本人看；对外只发不含行情数据的文字；原始逐笔数据不进公开仓库与 Discord（与 #407、AGENTS.md 现行红线一致）。
