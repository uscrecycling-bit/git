"""OF3：当天碰到关键价位的股票，拆开价上、上方、下方的主动买卖。观察，0 票。"""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from quant_lab import alpaca_data as ad  # noqa: E402
from quant_lab.level_footprint import labels, load_levels, split_level, touched_bar  # noqa: E402

OUT = ROOT / "data" / "level_footprint.csv"
MD = ROOT / "shared" / "关键价位拆分.md"
COLUMNS = ["日期", "代码", "价位", "角色", "来源", "最高", "最低", "收盘", "收盘位置",
           "价上买额", "价上卖额", "上方买额", "上方卖额", "下方买额", "下方卖额",
           "价上主动买占比", "上方占比", "上方主动买占比", "首次触价", "末次触价", "标签", "状态"]


def _history(path: Path) -> pd.DataFrame:
    if not path.is_file():
        return pd.DataFrame(columns=COLUMNS)
    old = pd.read_csv(path)
    for column in COLUMNS:
        if column not in old:
            old[column] = pd.NA
    return old


def _earlier(old: pd.DataFrame, symbol: str, level: float, role: str, session: str) -> list[float]:
    if old.empty:
        return []
    same = old.loc[old["代码"].eq(symbol) & old["角色"].eq(role) & (pd.to_numeric(old["价位"], errors="coerce").round(2) == round(level, 2))]
    same = same.loc[same["日期"].astype(str) < session].sort_values("日期")
    values = pd.to_numeric(same["价上主动买占比"], errors="coerce")
    return [None if pd.isna(value) else float(value) for value in values]


def screen(levels: pd.DataFrame, session: dict) -> set[str]:
    # 日线时间戳常在开盘前，不能从 9:30 起查，否则当天那根会被漏掉。
    start = pd.Timestamp(session["date"])
    end = start + pd.Timedelta(days=1)
    symbols = sorted(levels["代码"].unique())
    hit = set()
    daily = ad.bars(symbols, start, end, timeframe="1Day", adjustment="raw")
    for symbol, bars in daily.items():
        if bars.empty:
            continue
        high, low = float(bars["High"].iloc[-1]), float(bars["Low"].iloc[-1])
        mine = levels.loc[levels["代码"].eq(symbol)]
        if any(touched_bar(low, high, float(level)) for level in mine["价位"]):
            hit.add(symbol)
    return hit


def build(levels: pd.DataFrame, session: dict, old: pd.DataFrame) -> list[dict]:
    start = pd.Timestamp(f"{session['date']} {session['open']}", tz=ad.NY)
    end = pd.Timestamp(f"{session['date']} {session['close']}", tz=ad.NY)
    rows = []
    for symbol in sorted(screen(levels, session)):
        try:
            tape = ad.classify(ad.trades(symbol, start, end), bounds=(start, end))
        except Exception as exc:  # noqa: BLE001
            print(f"[OF3] {symbol} {type(exc).__name__}")
            continue
        mine = levels.loc[levels["代码"].eq(symbol)]
        for level in mine.itertuples(index=False):
            part = split_level(tape, float(level.价位))
            if part is None:
                continue
            prior = _earlier(old, symbol, float(level.价位), level.角色, session["date"])
            part.update({
                "日期": session["date"], "代码": symbol, "价位": round(float(level.价位), 2),
                "角色": level.角色, "来源": level.来源, "状态": "观察",
                "标签": labels(part["价上主动买占比"], part["上方占比"], part["上方主动买占比"], part["收盘位置"], prior),
            })
            rows.append(part)
    return rows


def render(rows: pd.DataFrame, session: str, level_count: int, note: str) -> str:
    lines = [
        f"# 关键价位拆分（{session or '无'}）",
        "",
        note,
        "",
        f"价位 {level_count} 条。碰到 = 当天最低价到最高价盖住价位。方向用现有涨跌规则。",
        "疑似吸收：价上主动买 ≥ 60%，且上方成交额 < 10%。突破有承接：上方主动买 ≥ 30%，且收盘在价位上方。",
        "衰竭：同一价位最近 3 次测试，价上主动买一次比一次少。标签是观察，0 票。",
        "",
    ]
    if rows.empty:
        lines += ["今天没有可计算的价位。", ""]
        return "\n".join(lines)
    show = rows.sort_values(["标签", "代码"], ascending=[False, True])
    lines += ["| 代码 | 价位 | 角色 | 收盘位置 | 价上主动买 | 上方占比 | 标签 |", "|---|---:|---|---|---:|---:|---|"]
    for row in show.head(40).itertuples(index=False):
        lines.append(
            f"| {row.代码} | {row.价位:g} | {row.角色} | {row.收盘位置 or ''} | {_pct(row.价上主动买占比)} | "
            f"{_pct(row.上方占比)} | {row.标签 or '—'} |")
    lines += ["", "原始逐笔不进仓库。", ""]
    return "\n".join(lines)


def _pct(value) -> str:
    return "—" if value is None or (isinstance(value, float) and pd.isna(value)) else f"{float(value):.0%}"


def _last_session() -> dict | None:
    today = str(pd.Timestamp.now(tz=ad.NY).date())
    start = str((pd.Timestamp(today) - pd.Timedelta(days=10)).date())
    now = pd.Timestamp.now(tz=ad.NY)
    done = []
    for row in ad.market_calendar(start, today):
        close = pd.Timestamp(f"{row['date']} {row['close']}", tz=ad.NY)
        if close <= now:
            done.append(row)
    return done[-1] if done else None


def main() -> int:
    levels = load_levels(ROOT)
    old = _history(OUT)
    if not ad.has_keys():
        text = render(pd.DataFrame(columns=COLUMNS), "", len(levels),
                      "这次没有 Alpaca 钥匙，没有判断哪些价位被碰到，也没有逐笔。不补造。")
        MD.write_text(text, encoding="utf-8", newline="\n")
        if not OUT.exists():
            pd.DataFrame(columns=COLUMNS).to_csv(OUT, index=False, lineterminator="\n")
        print("[OF3] 没有钥匙")
        return 0
    session = _last_session()
    if session is None:
        MD.write_text(render(pd.DataFrame(columns=COLUMNS), "", len(levels), "没有取到已收盘的交易日。"), encoding="utf-8", newline="\n")
        print("[OF3] 没有交易日")
        return 0
    rows = pd.DataFrame(build(levels, session, old))
    if rows.empty:
        merged = old
    else:
        merged = pd.concat([old, rows], ignore_index=True)
        merged = merged.drop_duplicates(["日期", "代码", "价位", "角色"], keep="last")
    merged.to_csv(OUT, index=False, lineterminator="\n")
    today = merged.loc[merged["日期"].astype(str).eq(session["date"])] if len(merged) else merged
    MD.write_text(render(today, session["date"], len(levels), "行情和逐笔来自 Alpaca SIP。缺的格子留空。"), encoding="utf-8", newline="\n")
    print(f"[OF3] {session['date']} 碰到 {len(today)} 条")
    return 0


if __name__ == "__main__":
    sys.exit(main())
