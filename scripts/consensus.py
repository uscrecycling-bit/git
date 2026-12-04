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
    day = pd.to_datetime(sig["日期"]).max() if len(sig) else pd.Timestamp.today()
    L = [f"# 模型共识 · {day:%Y-%m-%d}", "",
         "> 按 `shared/统一训练方案.md` 第六节投票。**已验证的模型和观察中的模型分开统计，不混在一起**（ChatGPT 审查意见）。不构成投资建议。", ""]

    def table(c):
        if c.empty:
            return ["（没有）", ""]
        out = ["| 代码 | 看多票 | 看空票 | 净票 | 共识 | 哪些模型 |", "|---|---:|---:|---:|---|---|"]
        out += [f"| {r['代码']} | {r['看多']:g} | {r['看空']:g} | {r['净票']:+g} | {r['共识']} | {r['模型']} |" for _, r in c.iterrows()]
        return out + [""]

    L += ["## 一、已验证模型的共识（状态为「有效」「部分有效」）", ""] + table(sg.consensus(sig, statuses=sg.VALIDATED))
    L += ["目前还没有模型达到「有效」；这一栏为空是正常的。", "",
          "## 二、观察中的模型（只作参考，不进入决策）", ""] + table(sg.consensus(sig, statuses=("观察",)))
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
