# Muse 取数说明（2026-12-23，Claude 整理；链接已不登录实测可开）

**数据都在公开库 `uscrecycling-bit/git` 的 main 分支，不需要登录、token 或私库权限。** 私库 `sqrc-data` 目前是空的，不要去那里找。

## 怎么取
地址 = `https://raw.githubusercontent.com/uscrecycling-bit/git/main/` + 文件路径。
- 不要打开 `github.com/.../tree/...` 或 `/blob/...` 网页：`data/kline` 有三千多个文件，网页列不全；表格也读不完整。直接按代码拼地址。
- 中文文件名打不开时要做 URL 编码（下表已编码）。
- 代码用大写。404 表示这只股票没有这项数据，写“无数据”，不要猜、不要换来源冒充。

## 先读这几个
| 内容 | 地址（接在上面的前缀后面） |
|---|---|
| 评分卡（最小，先试这个） | `docs/scorecard.json` |
| 6A 统一结果 | `docs/sixa.json`（约 1.8 MB） |
| 哪些数据更新到哪天 | `shared/%E6%95%B0%E6%8D%AE%E5%BA%93%E4%BD%93%E6%A3%80.md` |
| 共振榜 | `shared/%E5%85%B1%E6%8C%AF%E6%A6%9C.md` |
| 主力资金榜 | `shared/%E4%B8%BB%E5%8A%9B%E8%B5%84%E9%87%91%E6%A6%9C.md` |

## 按股票取（以 NVDA 为例，换代码即可）
| 内容 | 路径 | 范围 |
|---|---|---|
| 日 K | `data/kline/NVDA.csv` | 约 3100 只，2016 年起 |
| 主力资金 | `data/flow/NVDA.csv` | 约 1400 只；“大单净买”已含特大单 |
| 期权历史（P/C、IV） | `data/options_hist/NVDA.csv` | 约 800 只 |
| 期权大单（收盘汇总） | `data/option_flow/NVDA.csv` | 只有关注股；分不出买卖方向 |
| 场外卖空 | `data/finra_short/NVDA.csv` | 只有关注股 |
| 暗池大单看板 | `reports/darkpool_board/2026-12-22.csv` | 换日期；红绿是推断 |

大文件（全市场面板）在 Release：`https://github.com/uscrecycling-bit/git/releases/tag/data-prices`。

## 注意
- 都是收盘后数据，通常是上一交易日。用之前先看最后一行日期。
- **盘中实时数据拿不到是正常的**：公开库不能放实时行情，只有加密日志；由 Claude 直接发给用户。
- 只读。结论写进 `data/signals/ai_muse.csv` 或 `shared/`；不要自己补造数据。

## 还是取不到时
把用的完整地址、返回的错误（404、403、超时、内容被截断）和时间告诉用户，转给 Claude。
如果 Muse 所在环境不能联网，请用户下载 CSV 后上传给 Muse。
