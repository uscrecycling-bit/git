"""把每天采集好的数据搬进私库 sqrc-data（用户 2026-12-23：订阅数据都放私库，自动进去）。

由 mirror-private.yml 在采集任务完成后运行。只复制、不删除；新文件比私库里的少很多行时不覆盖（防止坏数据冲掉好数据）。
写一份 目录.csv：每种数据多少只、最新日期、多少只是最新的。日志公开，只写数量。
python scripts/mirror_private.py <私库目录>"""
from __future__ import annotations

import csv
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SETS = ["kline", "flow", "options_hist", "options_feat", "options_chain", "options_oi", "options_unusual", "option_flow",
        "options_daily", "darkpool", "darkpool_position"]
DATE = ("日期", "date", "session_date")


def shrinks(new: bytes, old: bytes) -> bool:
    a, b = new.count(b"\n"), old.count(b"\n")
    return a < b - max(3, 0.02 * b)


def copy(src: Path, dst: Path) -> tuple[int, list[str]]:
    changed, held = 0, []
    for p in sorted(x for x in src.rglob("*") if x.is_file() and x.suffix != ".tmp"):
        q = dst / p.relative_to(src)
        new = p.read_bytes()
        if q.is_file():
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


def last_date(p: Path) -> str:
    """按日期列取最后一行的日期；文件按日期排好，不用整份读。"""
    with open(p, encoding="utf-8-sig", newline="") as f:
        head = next(csv.reader([f.readline()]), [])
    i = next((head.index(c) for c in DATE if c in head), None)
    if i is None:
        return ""
    with open(p, "rb") as f:
        f.seek(max(0, p.stat().st_size - 8192))
        lines = f.read().decode("utf-8", "ignore").strip().splitlines()
    row = next(csv.reader([lines[-1]]), []) if len(lines) > 0 else []
    return row[i][:10] if len(row) > i and row[i][:2] == "20" else ""


def catalog(dst: Path) -> list[list]:
    rows = []
    for s in SETS + ["flow_history"]:
        files = sorted((dst / s).glob("*.csv"))
        if not files:
            continue
        dates = [d for d in map(last_date, files) if d]
        top = max(dates, default="") or (files[-1].stem if files[-1].stem[:2] == "20" else "")
        rows.append([s, len(files), top, sum(d == top for d in dates) if dates else ""])
    return rows


def main(argv: list[str]) -> int:
    dst = Path(argv[0])
    total, held = 0, []
    for s in SETS:
        if (ROOT / "data" / s).is_dir():
            n, h = copy(ROOT / "data" / s, dst / s)
            total += n
            held += [f"{s}/{x}" for x in h]
            print(f"{s}：更新 {n} 个文件" + (f"，{len(h)} 个行数变少，没有覆盖" if h else ""))
    for name, src in (("重点股.txt", "focus.txt"),):
        shutil.copyfile(ROOT / src, dst / name)
    with open(dst / "目录.csv", "w", encoding="utf-8", newline="") as f:
        csv.writer(f).writerows([["文件夹", "文件数", "最新日期", "到最新日期的文件数"], *catalog(dst)])
    print(f"合计更新 {total} 个文件，暂不覆盖 {len(held)} 个")
    for x in held[:20]:
        print("::warning::行数变少，没有覆盖：" + x)
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
