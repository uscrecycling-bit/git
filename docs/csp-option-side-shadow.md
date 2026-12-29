# CSP 单腿期权方向影子管道（SQRC-OIE O01）

观察用，0 票，`PRODUCTION_WEIGHT = 0.0`。不构成投资建议。

统一框架：`shared/设计/SQRC-V3.0-统一框架.md`（commit `64d9ea8b13383757c09a2714f4d3418e5e30fbbb`）。模块：O01 逐笔与主动性。单腿 Call/Put 先于多腿。

## 目的

历史回放和盘中流用**同一条** Point72 [csp](https://github.com/Point72/csp) 图：成交边 + 报价边 → 每笔方向和来源。分类函数从现有实盘路径导入，不另写一套：

- `quant_lab.live_tape.Tape.classify_single_leg`（Lee-Ready 中间价两侧 + tick 规则）
- `quant_lab.live_flow_view.option_aggressor`
- 因果报价：`quote_ts <= execution_ts`，超过 1.5 秒视为过期；未来报价不用
- 判不出保持 `unk` / `?`，不猜

影子输出：`data/live_window/shadow_csp/<day>.jsonl`（紧凑字段）。默认关闭。不改 `/data`、录制、提醒、归档。

## 开关

```bash
pip install -r requirements-csp.txt
python scripts/csp_option_side_shadow.py --status
python scripts/csp_option_side_shadow.py --enable --mode replay --day 2026-12-28
python scripts/csp_option_side_shadow.py --enable --mode replay --day 2026-12-28 --parquet-root /path/to/sqrc-data
python scripts/csp_option_side_shadow.py --enable --mode live --day 2026-12-28 --seconds 30
python scripts/csp_option_side_shadow.py --enable --mode tail --day 2026-12-28 --tail data/live_window/ocim01/2026-12-28.jsonl --seconds 30
python scripts/csp_option_side_parity.py --day 2026-12-28 --threshold 0.99
```

或 `SQRC_CSP_SHADOW=1`。

回放输入：本机 `data/live_window/ocim01/<day>.jsonl`，以及私库 Parquet 分片 `option_ocim_trades` / `option_ocim_quotes`。盘中输入：本机 `http://127.0.0.1:8765/data`，或 jsonl 追加尾读。

## Windows

csp **0.19.1** 在 PyPI 提供 `win_amd64` 轮子（CPython 3.10–3.14），例如 `csp-0.19.1-cp312-cp312-win_amd64.whl`。家用 Windows 电脑本次未能直接开机安装；GitHub Actions `windows-latest` 用来验证 `pip install csp`。若本机没有轮子或导入失败，模块会报错退出，看盘主路径不受影响。无 32 位 / ARM Windows 轮子。

Linux（本环境与 GitHub Actions）已安装 csp 0.19.1 并跑回放一致性。

## 一致性

`scripts/csp_option_side_parity.py` 对比影子结果与当日已有方向（NBBO sidecar 的 `ocim_direction`、`--live` 文件、或 8765 `/data`）。输出重合笔数、一致率、混淆矩阵、不一致清单。低于 `--threshold` 时退出码 1。
