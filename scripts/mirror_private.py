"""把每天采集好的数据搬进私库 sqrc-data（用户 2026-12-23：订阅数据都放私库，自动进去）。

由 mirror-private.yml 在采集任务完成后运行。只复制、不删除；新文件比私库里的少很多行时不覆盖（防止坏数据冲掉好数据）。
日线、主力资金、期权历史每天整份重写会让私库每天胖几十 MB，所以：平时只写 daily/<种类>/<日期>.csv（当天全部股票一份），
新股票马上加；整份文件周末更新一次（或加 --full）。
写一份 目录.csv：每种数据多少只、最新日期、多少只是最新的。日志公开，只写数量。
python scripts/mirror_private.py <私库目录>"""
from __future__ import annotations

import csv
import io
import shutil
import sys
from datetime import date, datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

ROOT = Path(__file__).resolve().parents[1]
SETS = ["kline", "flow", "options_hist", "options_feat", "options_chain", "options_oi", "options_unusual", "option_flow",
        "options_daily", "darkpool", "darkpool_position"]
BIG = {"kline", "flow", "options_hist"}
RECENT_DAYS = 10          # 每次重写最近 10 天的每日小份，补上晚到的数据
DATE = ("日期", "date", "session_date")


def shrinks(new: bytes, old: bytes) -> bool:
    a, b = new.count(b"\n"), old.count(b"\n")
    return a < b - max(3, 0.02 * b)


def copy(src: Path, dst: Path, only_new: bool = False) -> tuple[int, list[str]]:
    changed, held = 0, []
    for p in sorted(x for x in src.rglob("*") if x.is_file() and x.suffix != ".tmp"):
        q = dst / p.relative_to(src)
        new = p.read_bytes()
        if q.is_file():
            if only_new:
                continue
            old = q.read_bytes()
            if new == old:
                continue
            if p.suffix == ".csv" and shrinks(new, old):
                held.append(str(p.relative_to(src)))
                continue
        q.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(p, q)
        changed += 1
    return changed, held


def tail(p: Path) -> list[tuple[str, dict]]:
    """文件末尾几行：[(日期, 整行)]。文件按日期排好，不用整份读。"""
    with open(p, encoding="utf-8-sig", newline="") as f:
        head = next(csv.reader([f.readline()]), [])
    i = next((head.index(c) for c in DATE if c in head), None)
    if i is None:
        return []
    with open(p, "rb") as f:
        f.seek(max(0, p.stat().st_size - 8192))
        lines = f.read().decode("utf-8", "ignore").strip().splitlines()
    return [(r[i][:10], dict(zip(head, r))) for r in csv.reader(lines) if len(r) == len(head) and r[i][:2] == "20"]


def last_date(p: Path) -> str:
    t = tail(p)
    return t[-1][0] if t else ""


def daily(src: Path, dst: Path, today: date) -> int:
    """最近几天，每天一份：全部股票当天那一行，第一列是代码。"""
    since = (today - timedelta(days=RECENT_DAYS)).isoformat()
    days: dict[str, list[dict]] = {}
    cols: dict[str, None] = {"代码": None}
    for p in sorted(src.glob("*.csv")):
        for d, row in {d: r for d, r in tail(p) if d >= since}.items():
            days.setdefault(d, []).append({"代码": p.stem} | row)
            cols.update(dict.fromkeys(row))
    dst.mkdir(parents=True, exist_ok=True)
    changed = 0
    for d, rows in days.items():
        buf = io.StringIO()
        w = csv.DictWriter(buf, list(cols), restval="", lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
        new, q = buf.getvalue().encode(), dst / f"{d}.csv"
        if not q.is_file() or (q.read_bytes() != new and not shrinks(new, q.read_bytes())):
            q.write_bytes(new)
            changed += 1
    return changed


def catalog(dst: Path) -> list[list]:
    rows = []
    for s in SETS + ["flow_history"] + [f"daily/{b}" for b in sorted(BIG)]:
        files = sorted((dst / s).glob("*.csv"))
        if not files:
            continue
        if s.startswith("daily/"):
            rows.append([s, len(files), files[-1].stem, files[-1].read_bytes().count(b"\n") - 1])
            continue
        dates = [d for d in map(last_date, files) if d]
        top = max(dates, default="") or (files[-1].stem if files[-1].stem[:2] == "20" else "")
        rows.append([s, len(files), top, sum(d == top for d in dates) if dates else ""])
    return rows


def main(argv: list[str]) -> int:
    dst = Path(argv[0])
    today = datetime.now(ZoneInfo("America/New_York")).date()
    full = "--full" in argv or today.weekday() >= 5
    total, held = 0, []
    for s in SETS:
        if (ROOT / "data" / s).is_dir():
            n, h = copy(ROOT / "data" / s, dst / s, only_new=s in BIG and not full)
            if s in BIG:
                n += daily(ROOT / "data" / s, dst / "daily" / s, today)
            total += n
            held += [f"{s}/{x}" for x in h]
            print(f"{s}：更新 {n} 个文件" + (f"，{len(h)} 个行数变少，没有覆盖" if h else ""))
    for name, src in (("重点股.txt", "focus.txt"),):
        shutil.copyfile(ROOT / src, dst / name)
    with open(dst / "目录.csv", "w", encoding="utf-8", newline="") as f:
        csv.writer(f).writerows([["文件夹", "文件数", "最新日期", "最新日期的股票数"], *catalog(dst)])
    print(f"合计更新 {total} 个文件，暂不覆盖 {len(held)} 个")
    for x in held[:20]:
        print("::warning::行数变少，没有覆盖：" + x)
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
