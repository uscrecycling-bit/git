# KP1 独立录制器

任务单：[Issue #407](https://github.com/uscrecycling-bit/git/issues/407)。模块：SQRC-OIE O01。观察用，0 票，`PRODUCTION_WEIGHT = 0.0`。不构成投资建议。

已读 commit：
- main `1c6b145a37af45bcc2a0fa55a186d0e20136f7d2`
- `AGENTS.md` blob `1962bae88589968e4d12f0ea6e48446d45b200b0`（文件最后提交 `79d179491862d6a98a01600a74ab2e6bae522e95`）
- `CLAUDE.md` blob `65a74053460ff62489690b86261ab4daca19aa21`（文件最后提交 `6732e839a1906620788428703f811076d03b5233`）
- `shared/设计/SQRC-V3.0-统一框架.md` blob `b51696a4f0b953dbd00bcd7cdffe52f4183638bc`（文件最后提交 `64d9ea8b13383757c09a2714f4d3418e5e30fbbb`）

## 做什么
独立进程 `scripts/kp1_recorder.py`：期权成交、期权报价、暗池在同一个程序里。期权成交和报价共用一条 OPRA 连接。只追加小时文件，沿用 `data/live_window/<stream>/<日期>/<HH>.jsonl`。报价放内存，有上限，满了先清最旧的。没有可用报价时方向写 `?`，立刻落盘，不等网络补报价。不引用画面代码。不自动重启，不装到电脑上。

## 已结束小时
不再往已冻结或已压缩的小时文件追加。迟到的行写入新的 `HH.partNNN.jsonl`。静止一段时间后才压缩；压缩前后核对有效行数，明文只在核对通过且文件大小未变时删除。这样避开 `compress_finished_shard` 读完后新追加行被删的问题。

## 崩溃与半行
启动时只隔离最后一条残缺行到 `.jsonl.bad`，再截掉这一截尾巴。完整有效行不动。按 `event_key` 去重。`kill -9` 后再启动，已写盘的行不少、不重复。

## 退回
本 PR 只新增文件，不改现有 8765 看盘路径。不合入则行为与现在相同。若已合入但未安装，删掉本分支新增文件即可。若已在电脑上手动启动 KP1，停掉该进程，继续用原来的看盘录制。不要在美东 09:30–16:15 切换。
