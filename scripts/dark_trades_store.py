"""暗池大单逐笔存进私库 sqrc-data/darkpool_trades/<日期>.csv（用户 2026-12-23：数据放入私库）。

场外单笔 ≥500 万美元（夜盘 ≥100 万，和电脑窗口同一口径），前一晚 21:00 夜盘到收盘后 4 小时（全天；当晚最后一次运行补齐盘后），一行一笔，附成交前的买卖价和推断方向。
只读行情；日志公开，只写笔数。python scripts/dark_trades_store.py <私库目录> [日期]
"""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
from live_window import dark_names  # noqa: E402

from quant_lab import alpaca_data as ad  # noqa: E402
from quant_lab import darkpool_board as db  # noqa: E402
from quant_lab import live_monitor as lm  # noqa: E402
from quant_lab import sip_sessions as ss  # noqa: E402
from quant_lab.live_tape import AFTER, NIGHT, NIGHT_BIG  # noqa: E402

NAMES = [*dark_names(), "PANW", "BIL"]  # 盘中窗口不看这两只，存档照存，方便和用户的图核对
COLS = ["日期", "时间", "代码", "时段", "价格", "股数", "成交额", "条件码", "作废", "买价", "卖价", "推断方向"]
README = """# 暗池大单逐笔明细（自动更新，只读）

`<日期>.csv`：当天场外（FINRA ADF / TRF，含暗池和券商内部撮合）单笔 ≥ 500 万美元（夜盘 ≥ 100 万）的成交，一行一笔。来源：Alpaca SIP。
- 时段：夜盘（前一晚 21:00–04:00，日期算第二天）、盘前（04:00 起）、盘中、盘后（收盘后 4 小时）。时间是美东。
- 推断方向：成交价高于成交前中间价算偏买，低于算偏卖，正好相等看上一笔涨跌；只是推断。
- 作废 = 是：后来取消或更正的，统计时去掉。
- 不是买卖信号；不能公开或转发。
"""


def rows(symbol: str, day: str, bounds) -> list[dict]:
    out, end = [], min(pd.Timestamp.now(tz=ad.NY), bounds[1] + AFTER)
    for p in db.big_prints(symbol, (bounds[0] - NIGHT + db.PRE_OPEN, end - db.AFTER_CLOSE), lm.session(), NIGHT_BIG):
        if p["notional"] < db.BIG and p["time"] >= bounds[0] - db.PRE_OPEN:
            continue
        q = db.prior_quote(symbol, p["time"], lm.session()) or {}
        when = "夜盘" if p["time"] < bounds[0] - db.PRE_OPEN else "盘前" if p["time"] < bounds[0] else "盘后" if p["time"] >= bounds[1] else "盘中"
        side = {"buy": "偏买", "sell": "偏卖"}.get(db.ref_side(p["price"], q, p["prev_price"]), "不明")
        out.append(dict(zip(COLS, [day, p["time"].strftime("%H:%M:%S.%f")[:-3], symbol, when, p["price"], p["size"], round(p["notional"]),
                                   "".join(p["conditions"]).strip(), "是" if p["void"] else "", q.get("bp"), q.get("ap"), side], strict=True)))
    return out


def store(folder: Path, day: str, d: pd.DataFrame) -> bool:
    box = folder / "darkpool_trades"
    box.mkdir(parents=True, exist_ok=True)
    (box / "README.md").write_text(README, encoding="utf-8")
    p = box / f"{day}.csv"
    if p.is_file() and len(d) < len(pd.read_csv(p)):  # 不如已有的完整就不覆盖
        return False
    d.to_csv(p, index=False)
    return True


def main(argv: list[str]) -> int:
    now = pd.Timestamp.now(tz=ad.NY)
    day = argv[1] if len(argv) > 1 and argv[1] else str(now.date())
    bounds = next(iter(ss.session_schedule(day, day).values()), None)
    if bounds is None or now < bounds[1] + db.AFTER_CLOSE:
        print("休市或收盘后数据还没齐")
        return 0
    got, bad = lm._each(lambda s: rows(s, day, bounds), NAMES)
    d = pd.DataFrame([r for part in got for r in part], columns=COLS).sort_values(["代码", "时间"])
    if d.empty:
        print("::error::没有取到任何暗池大单")
        return 1
    ok = store(Path(argv[0]), day, d)
    print(f"暗池明细：{d['代码'].nunique()} 只，{len(d)} 笔，失败 {len(bad)} 只；{'已写入' if ok else '不如已有的完整，没有覆盖'}")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
