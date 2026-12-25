#!/usr/bin/env python3
"""SSD 每日数据自动质检（DME / SSD Daily Automated Data Quality Audit）。

SQRC V3.1 目标架构中的 DME / SSD 数据质量控制落地脚本。
只用 Python 标准库，零额度，可在 DESKTOP-3OUA9AD、GitHub Actions 或任意机器上运行。
只读检查，不修改、不删除任何数据文件。

检查范围：
  - data/option_flow/*.csv
  - data/darkpool/direction_daily.csv
  - data/kline/*.csv
  - data/resonance_board.csv
  - docs/sixa.json

检查项：
  1. 编码：UTF-8 可读，无 UTF-16 / NUL 字节损坏
  2. 结构：必需列齐全，有数据行，关键字段非空
  3. 数值：K 线收盘价不为 0 或负数，成交量 / 名义金额不为负，日期为合法 ISO 日期，
     日频序列日期单调不减、无重复
  4. 新鲜度与缺口：最新日期落后多少个交易日，序列内部缺失的工作日，
     docs/sixa.json 中 status == "stale" 的数量

状态：PASS / WARN / FAIL / SKIP。
退出码：有 FAIL -> 1；--strict 时有 WARN 也 -> 1；否则 0。

用法：
  python scripts/ssd_data_audit.py --repo-root .
  python scripts/ssd_data_audit.py --repo-root . --json-out ssd_audit.json --strict
"""
from __future__ import annotations

import argparse
import csv
import datetime as dt
import io
import json
import sys
from collections import Counter
from pathlib import Path

PRODUCTION_WEIGHT = 0.0  # 质检脚本不参与任何正式权重
SCHEMA_VERSION = "sqrc.ssd_data_audit.v1"

PASS, WARN, FAIL, SKIP = "PASS", "WARN", "FAIL", "SKIP"

# NYSE 全日休市日（用于交易日缺口判断；提前收盘日照常算交易日）
NYSE_HOLIDAYS = {
    # 2025
    "2025-01-01", "2025-01-09", "2025-01-20", "2025-02-17", "2025-04-18",
    "2025-05-26", "2025-06-19", "2025-07-04", "2025-09-01", "2025-11-27", "2025-12-25",
    # 2026
    "2026-01-01", "2026-01-19", "2026-02-16", "2026-04-03", "2026-05-25",
    "2026-06-19", "2026-07-03", "2026-09-07", "2026-11-26", "2026-12-25",
    # 2027
    "2027-01-01", "2027-01-18", "2027-02-15", "2027-03-26", "2027-05-31",
    "2027-06-18", "2027-07-05", "2027-09-06", "2027-11-25", "2027-12-24",
}

DATASETS = {
    "option_flow": {
        "label": "期权资金流 data/option_flow/*.csv",
        "glob": "data/option_flow/*.csv",
        "required": ["session_date", "ticker", "call_volume", "put_volume", "call_premium", "put_premium"],
        "key_nonempty": ["session_date", "ticker"],
        "date_col": "session_date",
        "group_col": None,
        "nonnegative": ["call_volume", "put_volume", "call_premium", "put_premium", "big_trades",
                        "big_premium", "big_call_premium", "big_put_premium", "ultra_trades",
                        "multileg_premium", "single_call_premium", "single_put_premium"],
        "positive": [],
        "ohlc": False,
        "fresh_warn_lag": 2,
        "fresh_fail_lag": 6,
    },
    "darkpool_direction": {
        "label": "暗池方向 data/darkpool/direction_daily.csv",
        "path": "data/darkpool/direction_daily.csv",
        "required": ["session_date", "ticker", "off_trades", "off_volume", "off_notional",
                     "estimated_buy_notional", "estimated_sell_notional", "unknown_notional"],
        "key_nonempty": ["session_date", "ticker"],
        "date_col": "session_date",
        "group_col": "ticker",
        "nonnegative": ["off_trades", "off_volume", "off_notional", "estimated_buy_notional",
                        "estimated_sell_notional", "unknown_notional", "inside_spread_notional",
                        "invalid_quote_notional", "block_buy_notional", "block_sell_notional"],
        "positive": [],
        "ohlc": False,
        "fresh_warn_lag": 2,
        "fresh_fail_lag": 6,
    },
    "kline": {
        "label": "K 线日线 data/kline/*.csv",
        "glob": "data/kline/*.csv",
        "required": ["日期", "Open", "High", "Low", "Close", "Volume"],
        "key_nonempty": ["日期", "Close"],
        "date_col": "日期",
        "group_col": None,
        "nonnegative": ["Volume"],
        "positive": ["Open", "High", "Low", "Close"],
        "ohlc": True,
        "fresh_warn_lag": 2,
        "fresh_fail_lag": 6,
    },
    "resonance_board": {
        "label": "共振板 data/resonance_board.csv",
        "path": "data/resonance_board.csv",
        "required": ["代码", "price_as_of", "收盘"],
        "key_nonempty": ["代码", "price_as_of", "收盘"],
        "date_col": "price_as_of",
        "group_col": None,
        "nonnegative": [],
        "positive": ["收盘"],
        "ohlc": False,
        "cross_section": True,
        "fresh_warn_lag": 2,
        "fresh_fail_lag": 6,
    },
}


# 交易日历：优先用 data/kline/SPY.csv 的实际交易日（覆盖历史休市日），
# 超出 SPY 覆盖范围的日期退回“工作日且不在 NYSE_HOLIDAYS”规则。
_CAL: dict = {"days": None, "set": set(), "first": None, "last": None}


def set_calendar(days: list[dt.date] | None) -> None:
    days = sorted(set(days or []))
    _CAL["days"] = days or None
    _CAL["set"] = set(days)
    _CAL["first"] = days[0] if days else None
    _CAL["last"] = days[-1] if days else None


def load_spy_calendar(root: Path) -> list[dt.date]:
    spy = root / "data" / "kline" / "SPY.csv"
    if not spy.exists():
        return []
    try:
        text = spy.read_bytes().decode("utf-8-sig")
        rows = list(csv.DictReader(io.StringIO(text)))
    except (UnicodeDecodeError, csv.Error, OSError):
        return []
    out = []
    for r in rows:
        d = parse_iso_date(r.get("日期") or r.get("Date") or r.get("date") or "")
        if d:
            out.append(d)
    return out


def is_trading_day(d: dt.date) -> bool:
    if d.weekday() >= 5:
        return False
    if _CAL["days"] and _CAL["first"] <= d <= _CAL["last"]:
        return d in _CAL["set"]
    return d.isoformat() not in NYSE_HOLIDAYS


def trading_days_between(start: dt.date, end: dt.date) -> int:
    """交易日数量，满足 start < d <= end。"""
    if end <= start:
        return 0
    n, d = 0, start + dt.timedelta(days=1)
    while d <= end:
        if is_trading_day(d):
            n += 1
        d += dt.timedelta(days=1)
    return n


def missing_trading_days(dates: list[dt.date]) -> list[str]:
    """在序列首尾之间缺失的交易日。"""
    if len(dates) < 2:
        return []
    have = set(dates)
    out, d = [], min(dates) + dt.timedelta(days=1)
    last = max(dates)
    while d < last:
        if is_trading_day(d) and d not in have:
            out.append(d.isoformat())
        d += dt.timedelta(days=1)
    return out


def parse_iso_date(s: str) -> dt.date | None:
    s = (s or "").strip()
    if len(s) < 10:
        return None
    try:
        d = dt.date.fromisoformat(s[:10])
    except ValueError:
        return None
    # 要求严格 YYYY-MM-DD
    if s[:10] != d.isoformat():
        return None
    return d


def to_float(s: str) -> float | None:
    try:
        v = float(str(s).strip())
    except (TypeError, ValueError):
        return None
    if v != v or v in (float("inf"), float("-inf")):
        return None
    return v


class Check:
    def __init__(self, dataset: str, name: str):
        self.dataset, self.name = dataset, name
        self.status = PASS
        self.messages: list[str] = []
        self.details: dict = {}

    def add(self, status: str, msg: str) -> None:
        order = {PASS: 0, SKIP: 0, WARN: 1, FAIL: 2}
        if order[status] > order[self.status]:
            self.status = status
        if msg and len(self.messages) < 25:
            self.messages.append(msg)

    def as_dict(self) -> dict:
        return {"dataset": self.dataset, "check": self.name, "status": self.status,
                "messages": self.messages, "details": self.details}


def read_text_checked(path: Path, chk: Check) -> str | None:
    """编码检查：返回解码后的文本；损坏时记录 FAIL 并返回 None。"""
    try:
        raw = path.read_bytes()
    except OSError as exc:
        chk.add(FAIL, f"{path.name}: 无法读取 ({type(exc).__name__})")
        return None
    if raw.startswith(b"\xff\xfe") or raw.startswith(b"\xfe\xff"):
        chk.add(FAIL, f"{path.name}: UTF-16 BOM，文件疑似被转成 UTF-16")
        return None
    if b"\x00" in raw:
        chk.add(FAIL, f"{path.name}: 含 NUL 字节（UTF-16 或文件损坏）")
        return None
    try:
        text = raw.decode("utf-8-sig")
    except UnicodeDecodeError as exc:
        chk.add(FAIL, f"{path.name}: 不是合法 UTF-8 ({exc.reason} @ byte {exc.start})")
        return None
    return text


def audit_csv_file(path: Path, spec: dict, checks: dict[str, Check]) -> dict | None:
    ds = spec["_name"]
    enc, schema, values = checks["encoding"], checks["schema"], checks["values"]
    text = read_text_checked(path, enc)
    if text is None:
        return None
    try:
        rows = list(csv.reader(io.StringIO(text)))
    except csv.Error as exc:
        schema.add(FAIL, f"{path.name}: CSV 解析失败 ({exc})")
        return None
    if not rows:
        schema.add(FAIL, f"{path.name}: 空文件")
        return None
    header = [h.strip() for h in rows[0]]
    missing = [c for c in spec["required"] if c not in header]
    if missing:
        schema.add(FAIL, f"{path.name}: 缺少必需列 {missing}")
        return None
    body = [r for r in rows[1:] if any(c.strip() for c in r)]
    if not body:
        schema.add(FAIL, f"{path.name}: 只有表头，没有数据行")
        return None
    idx = {c: header.index(c) for c in header}
    recs = []
    for ln, r in enumerate(body, start=2):
        if len(r) != len(header):
            schema.add(WARN, f"{path.name}:{ln}: 列数 {len(r)} != 表头 {len(header)}")
        rec = {c: (r[i].strip() if i < len(r) else "") for c, i in idx.items()}
        rec["_line"] = ln
        recs.append(rec)
    for c in spec["key_nonempty"]:
        empties = [rec["_line"] for rec in recs if rec.get(c, "") == ""]
        if empties:
            schema.add(FAIL, f"{path.name}: 关键列 {c} 有 {len(empties)} 个空值（行 {empties[:5]}）")

    # 日期
    dates: list[tuple[dt.date, dict]] = []
    bad_dates = []
    for rec in recs:
        d = parse_iso_date(rec.get(spec["date_col"], ""))
        if d is None:
            bad_dates.append(rec["_line"])
        else:
            dates.append((d, rec))
    if bad_dates:
        values.add(FAIL, f"{path.name}: {spec['date_col']} 非法日期 {len(bad_dates)} 处（行 {bad_dates[:5]}）")

    # 数值
    for c in spec["nonnegative"]:
        if c not in idx:
            continue
        bad = []
        for rec in recs:
            v = rec.get(c, "")
            if v == "":
                continue
            f = to_float(v)
            if f is None:
                bad.append((rec["_line"], v))
            elif f < 0:
                bad.append((rec["_line"], v))
        if bad:
            values.add(FAIL, f"{path.name}: {c} 为负或非数值 {len(bad)} 处（例 行{bad[0][0]}={bad[0][1]}）")
    for c in spec["positive"]:
        if c not in idx:
            continue
        bad = []
        for rec in recs:
            v = rec.get(c, "")
            if v == "":
                continue
            f = to_float(v)
            if f is None or f <= 0:
                bad.append((rec["_line"], v))
        if bad:
            values.add(FAIL, f"{path.name}: {c} 为 0、负数或非数值 {len(bad)} 处（例 行{bad[0][0]}={bad[0][1]}）")
    if spec.get("ohlc"):
        bad = []
        for rec in recs:
            o, h, l, c = (to_float(rec.get(k, "")) for k in ("Open", "High", "Low", "Close"))
            if None in (o, h, l, c):
                continue
            if h < l or h < max(o, c) - 1e-9 or l > min(o, c) + 1e-9:
                bad.append(rec["_line"])
        if bad:
            values.add(WARN, f"{path.name}: OHLC 高低关系异常 {len(bad)} 处（行 {bad[:5]}）")

    # 单调与重复
    if not spec.get("cross_section"):
        if spec.get("group_col"):
            groups: dict[str, list[dt.date]] = {}
            for d, rec in dates:
                groups.setdefault(rec.get(spec["group_col"], ""), []).append(d)
        else:
            groups = {path.stem: [d for d, _ in dates]}
        for g, ds_ in groups.items():
            if any(ds_[i] < ds_[i - 1] for i in range(1, len(ds_))):
                values.add(FAIL, f"{path.name} [{g}]: 日期不是单调不减")
            dup = [d.isoformat() for d, n in Counter(ds_).items() if n > 1]
            if dup:
                values.add(FAIL, f"{path.name} [{g}]: 重复日期 {sorted(dup)[:5]}")
    else:
        codes = [rec.get("代码", "") for rec in recs]
        dup = [c for c, n in Counter(codes).items() if n > 1 and c]
        if dup:
            values.add(WARN, f"{path.name}: 重复代码 {len(dup)} 个（例 {dup[:5]}）")

    return {"file": path.name, "rows": len(recs), "dates": [d for d, _ in dates], "recs": recs}


def audit_dataset(root: Path, name: str, spec: dict, expected: dt.date | None) -> tuple[list[Check], dict]:
    spec = dict(spec, _name=name)
    checks = {k: Check(name, k) for k in ("encoding", "schema", "values", "freshness")}
    if "glob" in spec:
        files = sorted(root.glob(spec["glob"]))
    else:
        p = root / spec["path"]
        files = [p] if p.exists() else []
    summary: dict = {"files": len(files)}
    if not files:
        checks["schema"].status = FAIL
        checks["schema"].messages.append(f"未找到数据文件：{spec.get('glob') or spec.get('path')}")
        for k in ("encoding", "values", "freshness"):
            checks[k].status = SKIP
        return list(checks.values()), summary

    results = []
    for f in files:
        r = audit_csv_file(f, spec, checks)
        if r:
            results.append(r)
    summary["files_readable"] = len(results)
    summary["rows"] = sum(r["rows"] for r in results)

    all_dates = sorted({d for r in results for d in r["dates"]})
    fresh = checks["freshness"]
    if not all_dates:
        fresh.status = SKIP
        fresh.messages.append("没有可用日期，跳过新鲜度检查")
        return list(checks.values()), summary
    latest = all_dates[-1]
    summary["first_date"] = all_dates[0].isoformat()
    summary["latest_date"] = latest.isoformat()
    summary["distinct_dates"] = len(all_dates)
    ref = expected or latest
    lag = trading_days_between(latest, ref)
    summary["lag_trading_days"] = lag
    summary["reference_date"] = ref.isoformat()
    if lag >= spec["fresh_fail_lag"]:
        fresh.add(FAIL, f"最新日期 {latest} 落后参考日 {ref} {lag} 个交易日（>= {spec['fresh_fail_lag']}）")
    elif lag >= spec["fresh_warn_lag"]:
        fresh.add(WARN, f"最新日期 {latest} 落后参考日 {ref} {lag} 个交易日（>= {spec['fresh_warn_lag']}）")

    # 内部缺口
    gaps_total = 0
    gap_examples: list[str] = []
    stale_files: list[str] = []
    if spec.get("cross_section"):
        cnt = Counter(d for r in results for d in r["dates"])
        summary["date_distribution"] = {d.isoformat(): n for d, n in sorted(cnt.items())}
        old = sum(n for d, n in cnt.items() if d < latest)
        if old:
            fresh.add(WARN, f"{old}/{sum(cnt.values())} 行的 price_as_of 早于最新 {latest}")
    else:
        if spec.get("group_col"):
            series: dict[str, list[dt.date]] = {}
            for r in results:
                gi = spec["group_col"]
                for rec in r["recs"]:
                    d = parse_iso_date(rec.get(spec["date_col"], ""))
                    if d:
                        series.setdefault(f"{r['file']}[{rec.get(gi, '')}]", []).append(d)
        else:
            series = {r["file"]: r["dates"] for r in results}
        per_series_gaps = {}
        for key, ds_ in series.items():
            g = missing_trading_days(sorted(set(ds_)))
            if g:
                gaps_total += len(g)
                per_series_gaps[key] = g[:10]
                if len(gap_examples) < 10:
                    gap_examples.append(f"{key}: 缺 {', '.join(g[:5])}{' …' if len(g) > 5 else ''}")
            if ds_:
                slag = trading_days_between(max(ds_), ref)
                if slag >= spec["fresh_warn_lag"]:
                    stale_files.append(f"{key}@{max(ds_)}")
        summary["internal_gap_days"] = gaps_total
        if per_series_gaps:
            summary["internal_gaps"] = per_series_gaps
            fresh.add(WARN, f"序列内部缺少 {gaps_total} 个交易日；" + "；".join(gap_examples[:5]))
        if stale_files:
            summary["lagging_series"] = stale_files[:50]
            fresh.add(WARN, f"{len(stale_files)} 个序列的最新日期落后参考日 >= {spec['fresh_warn_lag']} 个交易日（例 {stale_files[:5]}）")
    if len(all_dates) < 30 and name in ("option_flow", "darkpool_direction"):
        fresh.add(WARN, f"历史厚度仅 {len(all_dates)} 个交易日（< 30），样本偏薄")
    return list(checks.values()), summary


def audit_sixa(root: Path, expected: dt.date | None) -> tuple[list[Check], dict]:
    name = "sixa_json"
    checks = {k: Check(name, k) for k in ("encoding", "schema", "freshness")}
    p = root / "docs" / "sixa.json"
    summary: dict = {}
    if not p.exists():
        checks["schema"].add(FAIL, "未找到 docs/sixa.json")
        checks["encoding"].status = SKIP
        checks["freshness"].status = SKIP
        return list(checks.values()), summary
    text = read_text_checked(p, checks["encoding"])
    if text is None:
        checks["schema"].status = SKIP
        checks["freshness"].status = SKIP
        return list(checks.values()), summary
    try:
        data = json.loads(text)
    except json.JSONDecodeError as exc:
        checks["schema"].add(FAIL, f"docs/sixa.json: JSON 解析失败 ({exc})")
        checks["freshness"].status = SKIP
        return list(checks.values()), summary
    if not isinstance(data, dict):
        checks["schema"].add(FAIL, "docs/sixa.json: 顶层不是对象")
        checks["freshness"].status = SKIP
        return list(checks.values()), summary
    for k in ("schema_version", "generated_at", "instruments"):
        if k not in data:
            checks["schema"].add(FAIL, f"docs/sixa.json: 缺少字段 {k}")
    instruments = data.get("instruments") or {}
    if not isinstance(instruments, dict) or not instruments:
        checks["schema"].add(FAIL, "docs/sixa.json: instruments 为空或格式不对")
        instruments = {}

    status_counter: Counter = Counter()
    stale_paths: list[str] = []

    def walk(o, path):
        if isinstance(o, dict):
            for k, v in o.items():
                if k == "status" and isinstance(v, str):
                    status_counter[v] += 1
                    if v == "stale":
                        stale_paths.append(".".join(path + [k]))
                walk(v, path + [k])
        elif isinstance(o, list):
            for i, v in enumerate(o):
                walk(v, path + [str(i)])

    walk(data, [])
    sqm_stale = [t for t, v in instruments.items() if isinstance(v, dict) and isinstance(v.get("sqm"), dict)
                 and v["sqm"].get("status") == "stale"]
    sqm_asof = Counter(str(v["sqm"].get("as_of")) for v in instruments.values()
                       if isinstance(v, dict) and isinstance(v.get("sqm"), dict) and v["sqm"].get("status") == "stale")
    summary.update({
        "generated_at": data.get("generated_at"),
        "last_allowed_close": data.get("last_allowed_close"),
        "instruments": len(instruments),
        "status_counts": dict(status_counter),
        "stale_total": len(stale_paths),
        "sqm_stale_instruments": len(sqm_stale),
        "sqm_stale_as_of": dict(sqm_asof),
    })
    fresh = checks["freshness"]
    if stale_paths:
        fresh.add(WARN, f"docs/sixa.json 有 {len(stale_paths)} 处 status=stale（其中 SQM {len(sqm_stale)} 只标的，as_of {dict(sqm_asof)}）")
        summary["stale_paths_sample"] = stale_paths[:10]
    lac = parse_iso_date(str(data.get("last_allowed_close") or ""))
    if lac and expected:
        lag = trading_days_between(lac, expected)
        summary["last_allowed_close_lag"] = lag
        if lag >= 6:
            fresh.add(FAIL, f"last_allowed_close {lac} 落后参考日 {expected} {lag} 个交易日")
        elif lag >= 2:
            fresh.add(WARN, f"last_allowed_close {lac} 落后参考日 {expected} {lag} 个交易日")
    return list(checks.values()), summary


def latest_reference_date(root: Path, as_of: str | None) -> dt.date | None:
    cal = load_spy_calendar(root)
    set_calendar(cal)
    if as_of:
        d = parse_iso_date(as_of)
        if d is None:
            raise SystemExit(f"--as-of 不是合法日期: {as_of}")
        return d
    if cal:
        return max(cal)
    today = dt.date.today()
    d = today
    while not is_trading_day(d):
        d -= dt.timedelta(days=1)
    return d


def run_audit(root: Path, as_of: str | None = None) -> dict:
    ref = latest_reference_date(root, as_of)
    checks: list[Check] = []
    datasets: dict = {}
    for name, spec in DATASETS.items():
        c, s = audit_dataset(root, name, spec, ref)
        checks.extend(c)
        datasets[name] = s
    c, s = audit_sixa(root, ref)
    checks.extend(c)
    datasets["sixa_json"] = s
    counts = Counter(ch.status for ch in checks)
    overall = FAIL if counts[FAIL] else (WARN if counts[WARN] else PASS)
    return {
        "schema_version": SCHEMA_VERSION,
        "production_weight": PRODUCTION_WEIGHT,
        "generated_at": dt.datetime.now().astimezone().isoformat(timespec="seconds"),
        "repo_root": str(root),
        "reference_date": ref.isoformat() if ref else None,
        "calendar": "SPY kline" if _CAL["days"] else "weekday+NYSE holidays",
        "overall": overall,
        "counts": {k: counts.get(k, 0) for k in (PASS, WARN, FAIL, SKIP)},
        "datasets": datasets,
        "checks": [ch.as_dict() for ch in checks],
    }


def format_summary(report: dict) -> str:
    lines = []
    lines.append("SSD 每日数据质检 / SSD Daily Data Quality Audit")
    lines.append(f"repo: {report['repo_root']}  参考交易日 reference: {report['reference_date']}")
    c = report["counts"]
    lines.append(f"总体 overall: {report['overall']}  (PASS {c[PASS]} / WARN {c[WARN]} / FAIL {c[FAIL]} / SKIP {c[SKIP]})")
    lines.append("")
    lines.append("数据集概览 / datasets:")
    for name, s in report["datasets"].items():
        bits = [f"{k}={v}" for k, v in s.items() if k in (
            "files", "rows", "first_date", "latest_date", "distinct_dates", "lag_trading_days",
            "internal_gap_days", "stale_total", "sqm_stale_instruments", "last_allowed_close")]
        lines.append(f"  - {name}: " + ", ".join(bits))
    lines.append("")
    lines.append("检查明细 / checks:")
    for ch in report["checks"]:
        lines.append(f"  [{ch['status']:<4}] {ch['dataset']}.{ch['check']}")
        for m in ch["messages"]:
            lines.append(f"         - {m}")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="SSD 每日数据自动质检（只读，标准库）")
    ap.add_argument("--repo-root", default=".", help="仓库根目录（默认当前目录）")
    ap.add_argument("--json-out", default=None, help="可选：把完整报告写成 JSON")
    ap.add_argument("--strict", action="store_true", help="有 WARN 也以退出码 1 结束")
    ap.add_argument("--as-of", default=None, help="参考交易日 YYYY-MM-DD（默认取 data/kline/SPY.csv 最新日期）")
    ap.add_argument("--quiet", action="store_true", help="不打印摘要")
    args = ap.parse_args(argv)
    root = Path(args.repo_root).resolve()
    if not root.is_dir():
        print(f"repo root 不存在: {root}", file=sys.stderr)
        return 2
    report = run_audit(root, args.as_of)
    if not args.quiet:
        print(format_summary(report))
    if args.json_out:
        out = Path(args.json_out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    if report["counts"][FAIL]:
        return 1
    if args.strict and report["counts"][WARN]:
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
