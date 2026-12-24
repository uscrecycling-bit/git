"""打印大盘三指数概率、影响因素、大盘状态和模拟账户仓位（只读仓库数据，不联网、不写文件；宏观日期由使用者另查）。

python scripts/market_panel_report.py
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from quant_lab import market_panel  # noqa: E402


def main() -> int:
    print("\n".join(market_panel.build(ROOT, ["另查官方日历"], save=False)))
    board = (ROOT / "shared/共振榜.md").read_text(encoding="utf-8").splitlines()
    print("## 大盘状态（操作系统第 ① 步）\n", board[0], "\n", next((x for x in board if x.startswith("**欧奈尔大盘状态**")), "未读到"))
    paper = (ROOT / "shared/模拟盘.md").read_text(encoding="utf-8").splitlines()
    print("\n## 模拟账户\n", paper[0], "\n", next((x for x in paper if x.startswith("**净值**")), "未读到"))
    return 0


if __name__ == "__main__":
    sys.exit(main())
