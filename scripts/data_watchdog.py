"""数据库看门狗：每天早上检查每份数据是不是最新、对应工作流上一轮有没有失败；
过期或失败就自动重跑那个工作流（GitHub REST，用工作流自带的 GITHUB_TOKEN），并写 shared/数据库体检.md。
不用人管。不打印任何密钥。
"""
from __future__ import annotations

import json
import os
import sys
import urllib.request
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
REPO = os.environ.get("GITHUB_REPOSITORY", "uscrecycling-bit/git")
TOKEN = os.environ.get("GH_TOKEN") or os.environ.get("GITHUB_TOKEN")

# 名称, 工作流文件, 取最新日期的函数, 允许落后的交易日数
def _manifest(key):
    def f():
        m = json.loads((ROOT / "data/prices_manifest.json").read_text(encoding="utf-8"))
        e = m.get("files", {}).get(key)
        return pd.Timestamp(e["last_session"]) if e else None
    return f


def _dir_max(folder, col="日期", sample=40):
    def f():
        files = sorted((ROOT / folder).glob("*.csv"))[:sample]
        best = None
        for p in files:
            try:
                d = pd.to_datetime(pd.read_csv(p, usecols=[col])[col]).max()
            except Exception:  # noqa: BLE001
                continue
            best = d if best is None or d > best else best
        return best
    return f


def _csv_last(path, col):
    def f():
        p = ROOT / path
        if not p.exists():
            return None
        x = pd.read_csv(p)
        return pd.to_datetime(x[col or x.columns[0]], errors="coerce").max()
    return f


def _sp500_last():
    def f():
        p = ROOT / "data/sp500_members_manifest.json"
        if not p.exists():
            return None
        d = json.loads(p.read_text(encoding="utf-8"))
        return pd.Timestamp(d["last_snapshot"]) if d.get("last_snapshot") else None
    return f


CHECKS = [
    ("行情面板（Alpaca）", "price-data.yml", _manifest("alpaca"), 1),
    ("全部股票特征", "price-data.yml", _manifest("features"), 1),
    ("暗池每日卖空量（FINRA）", "darkpool.yml", _manifest("finra"), 1),
    ("主力资金", "flow-backfill.yml", _dir_max("data/flow"), 1),
    ("期权历史", "options-hist.yml", _dir_max("data/options_hist"), 1),
    ("期权特征（ThetaData，周度）", "options-feat.yml", _dir_max("data/options_feat", col="date"), 7),
    ("DIX 暗池指数", "w3-panel.yml", _csv_last("data/dix/history.csv", "date"), 1),
    ("幸运模型", "w3-panel.yml", _csv_last("data/sbi/history.csv", None), 1),
    ("基本面（SEC，按申报日）", "fundamentals-macro.yml", _manifest("fundamentals"), 7),
    ("PIT 标普成分", "sp500-members.yml", _sp500_last(), 6),
]
WATCH_RUNS = sorted({c[1] for c in CHECKS} | {"free-data.yml", "extra-data.yml", "institutional-13f.yml"})


def _api(path, method="GET", body=None):
    if not TOKEN:
        return None
    req = urllib.request.Request(f"https://api.github.com/repos/{REPO}/{path}", method=method,
                                 data=json.dumps(body).encode() if body is not None else None,
                                 headers={"Authorization": f"Bearer {TOKEN}", "Accept": "application/vnd.github+json"})
    try:
        with urllib.request.urlopen(req, timeout=30) as r:
            txt = r.read()
            return json.loads(txt) if txt else {}
    except Exception as e:  # noqa: BLE001
        print(f"[看门狗] GitHub 接口失败 {path}: {type(e).__name__}")
        return None


def last_run(wf):
    r = _api(f"actions/workflows/{wf}/runs?per_page=1")
    return (r or {}).get("workflow_runs", [None])[0] if r and r.get("workflow_runs") else None


def dispatch(wf, dry):
    if dry:
        return "（演练，不重跑）"
    r = _api(f"actions/workflows/{wf}/dispatches", "POST", {"ref": "main"})
    return "已自动重跑" if r is not None else "重跑失败"


def expected_day(today):
    """今天早上检查时，最新数据至少应到上一个交易日（按 NYSE 日历，节假日不误报）。"""
    from quant_lab.unified_model import latest_exchange_session

    return pd.Timestamp(latest_exchange_session(today - pd.Timedelta(days=1)))


KEY_TOP = {"data/kline": 200, "data/flow": 100}      # 重点关注之外，再逐只盯成交额最大的这么多只


def last_date(p):
    """只读文件尾部，取最后一行的日期；读不出返回 None。"""
    try:
        with open(p, "rb") as fh:
            fh.seek(0, 2)
            fh.seek(max(fh.tell() - 4000, 0))
            tail = fh.read().decode("utf-8", "ignore").strip().splitlines()[-1]
        return pd.Timestamp(tail.split(",")[0])
    except Exception:  # noqa: BLE001
        return None


def key_tickers(top):
    focus = [x.strip().upper() for x in (ROOT / "focus.txt").read_text(encoding="utf-8").splitlines() if x.strip() and not x.startswith("#")]
    p = ROOT / "data/universe_liquid.csv"
    big = pd.read_csv(p)["代码"].astype(str).head(top).tolist() if p.is_file() else []
    return list(dict.fromkeys(focus + big)), set(focus)


def lagging(folder, want):
    """重点股和大盘股里没更新到 want 的，返回 [(代码, 最后日期, 是否重点股)]，重点股在前。
    整体覆盖率会掩盖个股：2026-12-22 日 K 覆盖 89% 显示正常，COST、MA、MRK 却停了 4 天。"""
    names, focus = key_tickers(KEY_TOP[folder])
    out = []
    for t in names:
        d = max((x for x in (last_date(ROOT / folder / f"{t.replace(a, b)}.csv") for a, b in (("-", "."), (".", "-"))) if x is not None), default=None)
        if d is None or d < want:
            out.append((t, d, t in focus))
    return out


def lag_line(name, rows, limit=10):
    if not rows:
        return None
    show = "、".join(f"{'⭐' if f else ''}{t}（{'没有数据' if d is None else f'停在 {d:%m-%d}'}）" for t, d, f in rows[:limit])
    return f"{name}没更新 {len(rows)} 只：{show}" + (" 等" if len(rows) > limit else "")


def coverage(folder, want, col="日期"):
    """覆盖率：最后一行日期 ≥ want 的文件占比（用户 2026-12-11：只看“最新一份”会掩盖只更新了 24% 的情况）。"""
    files = list((ROOT / folder).glob("*.csv"))
    if not files:
        return 0, 0
    fresh = 0
    for p in files:
        d = last_date(p)
        fresh += d is not None and d >= want
    return fresh, len(files)


REPORTS = [("共振榜", "shared/共振榜.md"), ("主力资金榜", "shared/主力资金榜.md"), ("大盘评分卡", "shared/大盘评分.md")]


def report_day(path):
    import re
    p = ROOT / path
    if not p.exists():
        return None
    m = re.search(r"(20\d\d-\d\d-\d\d)", p.read_text(encoding="utf-8").splitlines()[0])
    return pd.Timestamp(m.group(1)) if m else None


def notify(lines):
    hook = os.environ.get("DISCORD_WEBHOOK_URL")
    if not hook or not lines:
        return
    body = json.dumps({"content": ("⚠️ 数据体检：\n" + "\n".join(lines))[:1900]}).encode()
    try:
        urllib.request.urlopen(urllib.request.Request(hook, data=body, headers={"Content-Type": "application/json"}), timeout=20)
    except Exception as e:  # noqa: BLE001
        print("Discord 通知失败：", type(e).__name__)


def main(argv):
    dry = "--dry" in argv or not TOKEN
    today = pd.Timestamp.now(tz="America/New_York").tz_localize(None).normalize()
    want = expected_day(today)
    rows, redo = [], {}
    for name, wf, fn, lag in CHECKS:
        try:
            last = fn()
        except Exception:  # noqa: BLE001
            last = None
        behind = None if last is None else len(pd.bdate_range(last + pd.Timedelta(days=1), want))
        ok = behind is not None and behind <= lag - 1
        if not ok:
            redo.setdefault(wf, f"{name}过期")
        rows.append((name, "—" if last is None else str(last.date()), "✅" if ok else f"⚠️ 落后 {behind if behind is not None else '?'} 个交易日", wf))
    runs = []
    for wf in WATCH_RUNS:
        r = last_run(wf)
        if not r:
            runs.append((wf, "—", "—"))
            continue
        concl = r.get("conclusion") or r.get("status")
        runs.append((wf, r.get("created_at", "")[:16].replace("T", " "), concl))
        if r.get("conclusion") in ("failure", "timed_out", "startup_failure"):
            redo.setdefault(wf, "上一轮失败")
    acts = []
    for wf, why in redo.items():
        r = last_run(wf)
        if r and r.get("status") in ("queued", "in_progress"):
            acts.append((wf, why, "正在跑，不重复"))
            continue
        acts.append((wf, why, dispatch(wf, dry)))
    md = [f"# 数据库体检 · {today.date()}", "", "每天早上自动检查；过期或失败的工作流自动重跑，不用人管。", "",
          "| 数据 | 最新日期 | 状态 | 工作流 |", "|---|---|---|---|"]
    md += [f"| {a} | {b} | {c} | `{d}` |" for a, b, c, d in rows]
    md += ["", "## 工作流上一轮", "", "| 工作流 | 时间（UTC） | 结果 |", "|---|---|---|"]
    md += [f"| `{a}` | {b} | {c} |" for a, b, c in runs]
    md += ["", "## 自动处理", ""]
    md += [f"- `{a}`：{b} → {c}" for a, b, c in acts] or ["- 全部正常，没有要处理的"]
    alerts = [f"{a} {c}" for a, b, c, d in rows if c != "✅"]
    md += ["", "## 覆盖率（最新交易日有数据的股票占比，<80% 报警）", "", "| 数据 | 最新的 / 全部 | 覆盖率 |", "|---|---:|---:|"]
    for name, folder in [("主力资金（逐笔）", "data/flow"), ("日 K", "data/kline")]:
        f, n = coverage(folder, want)
        pct = 100 * f / n if n else 0
        md.append(f"| {name} | {f} / {n} | {'✅' if pct >= 80 else '⚠️'} {pct:.0f}% |")
        if pct < 80:
            alerts.append(f"{name}覆盖率 {pct:.0f}%（{f}/{n}）")
    md += ["", "## 重点股和大盘股逐只检查（⭐ = 重点关注）", ""]
    for name, folder in [("日 K ", "data/kline"), ("主力资金", "data/flow")]:
        line = lag_line(name, lagging(folder, want))
        md.append(f"- ⚠️ {line}" if line else f"- ✅ {name.strip()}全部最新")
        if line:
            alerts.append(line)
    md += ["", "## 报告是否最新", "", "| 报告 | 报告日期 | 状态 |", "|---|---|---|"]
    for name, path in REPORTS:
        d = report_day(path)
        ok = d is not None and d >= want
        md.append(f"| {name} | {'—' if d is None else d.date()} | {'✅' if ok else '⚠️ 没更新'} |")
        if not ok:
            alerts.append(f"{name}停在 {'—' if d is None else d.date()}")
    if not dry:
        notify(alerts)
    cov = [("期权历史（Alpaca）", len(list((ROOT / "data/options_hist").glob("*.csv")))),
           ("期权特征（ThetaData）", len(list((ROOT / "data/options_feat").glob("*.csv")))),
           ("主力资金", len(list((ROOT / "data/flow").glob("*.csv"))))]
    md += ["", "## 覆盖进度", ""] + [f"- {a}：{n} 只" for a, n in cov] + [""]
    (ROOT / "shared" / "数据库体检.md").write_text("\n".join(md), encoding="utf-8")
    print("\n".join(md))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))

