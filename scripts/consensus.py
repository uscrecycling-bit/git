"""每日模型共识 → shared/模型共识.md（统一训练方案第六节，第 1 阶段：投票）。不构成投资建议。"""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from quant_lab import signals as sg  # noqa: E402


def main():
    sig = sg.load_all()
    c = sg.consensus(sig)
    day = pd.to_datetime(sig["日期"]).max() if len(sig) else pd.Timestamp.today()
    L = [f"# 模型共识 · {day:%Y-%m-%d}", "",
         "> 按 `shared/统一训练方案.md` 第六节投票：状态为「有效」算 2 票，「部分有效」「观察」算 1 票，「无效」不计。",
         "> 现在所有模型都还是「观察」级别，共识只是汇总，不是买卖建议。不构成投资建议。", ""]
    if c.empty:
        L.append("今天没有信号。")
    else:
        L += ["| 代码 | 看多票 | 看空票 | 净票 | 共识 | 哪些模型 |", "|---|---:|---:|---:|---|---|"]
        L += [f"| {r['代码']} | {r['看多']:g} | {r['看空']:g} | {r['净票']:+g} | {r['共识']} | {r['模型']} |" for _, r in c.iterrows()]
    models = sig.groupby("模型").agg(最近=("日期", "max"), 条数=("代码", "size"), 状态=("状态", "last")) if len(sig) else pd.DataFrame()
    if len(models):
        L += ["", "## 参与的模型", "", "| 模型 | 最近信号日 | 累计信号 | 状态 |", "|---|---|---:|---|"]
        L += [f"| {m} | {r['最近']} | {r['条数']} | {r['状态']} |" for m, r in models.iterrows()]
    L += ["", "其他 AI 的判断可按第五节格式写进 `data/signals/ai_{名字}.csv`，会自动参与投票并单独跟踪准确率。"]
    text = "\n".join(L) + "\n"
    (ROOT / "shared" / "模型共识.md").write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
