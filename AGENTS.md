# 给 AI 智能体的使用说明（Claude / Muse / Duet / 其他）

这个仓库是一个美股量化研究系统（6A 框架：FA 基本面、TA 技术、MA 资金、SA 情绪、PA 政策、EA 事件）。
任何 AI 智能体都可以按下面的方式**读取结果**或**运行模型**。只做研究，不下单，不构成投资建议。

## 1. 只读结果（最简单，不需要运行任何代码）
| 想要什么 | 读哪个文件 | 格式 |
|---|---|---|
| 每只股票的评分、恐惧贪婪、暗池、IV、最近支撑/阻力和概率 | `docs/scorecard.json` | JSON，每只股票一条记录 |
| 盘中大盘、七大科技股、价位触发 | `shared/盘中.md` | Markdown |
| 收盘后价位提醒 | `shared/提醒.md` | Markdown |
| 各项研究结论（最新在最上面） | `shared/交接日志.md` | Markdown |
| 哪些信号测过、有效还是无效 | `shared/待检验.md` | Markdown 表格 |
| 关键价位清单 | `shared/监测价位.csv` | CSV：代码,价位,方向,说明 |
| 单只股票的详细报告 | `backtests/results/{stock,tech,vol,senti,levels,hourly}_<代码>.txt` | 文本 |
| 回测和检验结果 | `backtests/results/NN_*.txt` | 文本 |

公开仓库可直接用原始地址读取，例如：
`https://raw.githubusercontent.com/uscrecycling-bit/git/main/docs/scorecard.json`

## 2. 让 GitHub 运行模型（不需要本地环境）
- **快速报告**：Actions → “快速报告” → Run workflow，选类型（hourly / levels / tech / volume / sentiment / stock / scorecard），填股票代码。
  API 方式：`POST /repos/uscrecycling-bit/git/actions/workflows/quick-report.yml/dispatches`，
  body：`{"ref":"main","inputs":{"report":"levels","tickers":"NVDA TSLA"}}`
- **回测 / 研究**：在 `backtests/request.txt` 末尾追加 `EXAMPLES=<脚本名>` 和 `STOCKS=<代码>` 并提交，结果写回 `backtests/results/`。
- 需要仓库写权限（细粒度 token，只授权本仓库 Contents 读写 + Actions 写）。

## 3. 本地运行
```bash
git clone https://github.com/uscrecycling-bit/git && cd git
pip install -r requirements.txt
python scripts/levels_report.py NVDA        # 阻力/支撑 + 资金
python scripts/scorecard.py                 # 评分卡 → docs/scorecard.json
python examples/14_ml_model.py              # 自己的 ML 模型（LightGBM 前进式）
```

## 4. 协作规则
- **先读 `shared/统一训练方案.md`**：想法登记格式、统一检验标准、统一信号格式（`data/signals/*.csv`）、合并与晋级规则都在那里。
- 结论以回测为准：没有经过检验的信号只能叫“观察”。新想法写进 `shared/待检验.md`。
- 只追加、不删除别人在 `shared/` 里写的内容；代码改动（`scripts/`、`quant_lab/`、`examples/`、`.github/`）交给 Claude，并附测试。
- 不提交密钥、账号或个人信息；密钥只放 GitHub Secrets。
- 不代替用户下单、发消息或做交易决定。

Muse 的详细分工见 `shared/给Muse的说明.md`；ChatGPT 的见 `shared/给ChatGPT的说明.md`。
