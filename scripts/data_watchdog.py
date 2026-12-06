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
]
WATCH_RUNS = sorted({c[1] for c in CHECKS} | {"free-data.yml", "extra-data.yml"})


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
    """今天早上检查时，最新数据至少应到上一个交易日（忽略节假日，节假日会多报一次，无害）。"""
    return (today - pd.tseries.offsets.BDay(1)).normalize()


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
    cov = [("期权历史（Alpaca）", len(list((ROOT / "data/options_hist").glob("*.csv")))),
           ("期权特征（ThetaData）", len(list((ROOT / "data/options_feat").glob("*.csv")))),
           ("主力资金", len(list((ROOT / "data/flow").glob("*.csv"))))]
    md += ["", "## 覆盖进度", ""] + [f"- {a}：{n} 只" for a, n in cov] + [""]
    (ROOT / "shared" / "数据库体检.md").write_text("\n".join(md), encoding="utf-8")
    print("\n".join(md))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
