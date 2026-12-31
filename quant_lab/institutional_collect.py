"""六大机构持仓的联网采集（Issue #454）。只读 SEC 官方文件和 PSH 官方网站；按 accession 缓存，只下载没见过的申报。

目录 data/institutional_13f/：
  filings/<accession>.json  每份 13F 的封面信息和持仓行（解析成功才写入，之后不再改）
  prices.json               {季度末: {CUSIP: [代码, 收盘价, 日期]}}，来自 SEC FTD 文件；查过没有的记 null
  events.json               13D / 13G 及修订
  psh.json                  PSH 官方文件清单和月报持仓名单
  state.json                提醒去重、失败记录、最后成功时间
"""
from __future__ import annotations

import io
import json
import os
import re
import tempfile
import xml.etree.ElementTree as ET
import zipfile
from datetime import datetime, timezone
from html import unescape
from pathlib import Path

from quant_lab import institutional_13f as core
from quant_lab import sec_smart_money as sm

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "institutional_13f"
FTD = "https://www.sec.gov/files/data/fails-deliver-data/cnsfails{}b.zip"
PSH_PAGE = "https://pershingsquareholdings.com/materials/"
UTC = timezone.utc


def now_iso() -> str:
    return datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def read_json(path: Path, default):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return default


def write_json(path: Path, obj) -> None:
    """先写临时文件再改名：中途失败时旧文件原样保留。"""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            json.dump(obj, fh, ensure_ascii=False, separators=(",", ":"), sort_keys=True)
        os.chmod(tmp, 0o644)
        os.replace(tmp, path)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise


# ---------------------------------------------------------------- 13F 解析

def parse_cover(xml: bytes) -> dict:
    root = ET.fromstring(xml)
    first = lambda tag: sm._find(root, tag)  # noqa: E731
    total = first("tableEntryTotal")
    return {"amendment": first("amendmentType") or "", "report_type": first("reportType") or "",
            "entry_total": int(total) if total and total.isdigit() else None, "value_total": sm._f(first("tableValueTotal")) or None}


def parse_table(xml: bytes) -> list[dict]:
    rows = []
    for r in sm._xml_rows(ET.fromstring(xml), "infoTable"):
        cusip = (r.get("cusip") or "").strip().upper().zfill(9)
        if not re.fullmatch(r"[0-9A-Z]{9}", cusip) or not r.get("value") or not r.get("sshPrnamt"):
            raise ValueError("持仓行缺 CUSIP、市值或股数")          # 宁可整份不用，也不漏行造成假清仓
        rows.append({"cusip": cusip, "issuer": r.get("nameOfIssuer", ""), "title": r.get("titleOfClass", ""), "value": float(r["value"].replace(",", "")),
                     "shares": float(r["sshPrnamt"].replace(",", "")), "share_type": r.get("sshPrnamtType", "SH"), "put_call": r.get("putCall", "")})
    return rows


def fetch_filing(cik: int, meta: dict) -> dict:
    base = f"https://www.sec.gov/Archives/edgar/data/{cik}/{meta['accession'].replace('-', '')}"
    names = [i["name"] for i in sm._get(base + "/index.json").json()["directory"]["item"] if i["name"].lower().endswith(".xml")]
    cover = next((n for n in names if "primary" in n.lower()), None)
    tables = [n for n in names if n != cover]
    if not cover or len(tables) != 1:
        raise ValueError(f"文件结构异常：封面 {bool(cover)}，持仓表 {len(tables)} 个")
    f = {**meta, "cik": cik, **parse_cover(sm._get(f"{base}/{cover}").content), "rows": parse_table(sm._get(f"{base}/{tables[0]}").content), "fetched": now_iso()}
    if not f["rows"] or f["entry_total"] is not None and f["entry_total"] != len(f["rows"]):
        raise ValueError(f"封面写 {f['entry_total']} 行，解析到 {len(f['rows'])} 行")
    return f


def recent(cik: int) -> list[dict]:
    r = sm._get(f"https://data.sec.gov/submissions/CIK{cik:010d}.json").json()["filings"]["recent"]
    return [{"form": f, "accession": a, "filed": d, "period": p, "accepted": t, "doc": doc} for f, a, d, p, t, doc in
            zip(r["form"], r["accessionNumber"], r["filingDate"], r["reportDate"], r["acceptanceDateTime"], r["primaryDocument"])]


def event_of(inst: str, cik: int, m: dict) -> dict:
    return {"inst": inst, "form": m["form"], "accession": m["accession"], "filed": m["filed"], "accepted": m["accepted"], "issuer": "",
            "url": f"https://www.sec.gov/Archives/edgar/data/{cik}/{m['accession'].replace('-', '')}/{m['accession']}-index.htm"}


def event_subject(html: str) -> tuple[str, int | None]:
    """13D/G 的标的公司（SEC 索引页的 “Subject”）名称和 CIK；取不到留空，不猜。"""
    m = re.search(r'companyName">\s*([^<]+?)\s*\(Subject\)(.{0,400})', html, re.I | re.S)
    if not m:
        return "", None
    cik = re.search(r"CIK=0*(\d+)", m.group(2))
    return unescape(m.group(1)).strip(), int(cik.group(1)) if cik else None


def collect_sec(data: Path, quarters: list[str]) -> tuple[list[dict], list[dict], list[str]]:
    """返回（全部可用申报, 13D/G 事件, 错误）。一家失败不影响其他家；已缓存的申报始终保留。"""
    folder, errors, broken = data / "filings", [], []
    cached = {p.stem: read_json(p, {}) for p in sorted(folder.glob("*.json"))} if folder.exists() else {}
    events = {e["accession"]: e for e in read_json(data / "events.json", [])}
    for key, inst in core.INSTITUTIONS.items():
        for cik in [e["cik"] for e in inst["entities"]] + inst.get("watch", []):
            try:
                metas = recent(cik)
            except Exception as e:  # noqa: BLE001
                errors.append(f"{inst['name']}（CIK {cik}）目录：{type(e).__name__}")
                continue
            for m in metas:
                if m["form"].startswith("13F-HR") and m["period"] in quarters and m["accession"] not in cached and cik not in inst.get("watch", []):
                    try:
                        cached[m["accession"]] = f = fetch_filing(cik, {**m, "inst": key})
                        write_json(folder / f"{m['accession']}.json", f)
                    except Exception as e:  # noqa: BLE001
                        errors.append(f"{inst['name']} {m['accession']}：{type(e).__name__} {str(e)[:80] if isinstance(e, ValueError) else ''}")
                        broken.append({**m, "inst": key, "cik": cik, "rows": [], "error": True})
                elif m["form"].startswith("13F-HR") and cik in inst.get("watch", []) and m["period"] >= quarters[0]:
                    errors.append(f"{inst['name']}：关联主体 CIK {cik} 也报了 {m['period']} 持仓，需人工核对是否重复")
                elif re.match(r"(SC|SCHEDULE) 13[DG]", m["form"]) and m["filed"] >= quarters[-1] and m["accession"] not in events:
                    ev = event_of(key, cik, m)
                    try:
                        ev["issuer"], subject = event_subject(sm._get(ev["url"]).text)
                        ev["about_self"] = subject in [e["cik"] for e in inst["entities"]]   # 别人申报持有该机构自己的股票，不是它的操作
                    except Exception:  # noqa: BLE001  标的取不到不影响事件本身
                        pass
                    events[ev["accession"]] = ev
    ev = sorted(events.values(), key=lambda e: (e["filed"], e["accession"]), reverse=True)
    if ev:
        write_json(data / "events.json", ev)
    return list(cached.values()) + broken, ev, errors


# ---------------------------------------------------------------- 季末参考价和代码（SEC FTD 文件）

def parse_ftd(blob: bytes, wanted: set[str], until: str) -> dict[str, list]:
    """每个 CUSIP 取季度末或之前最后一条：[代码, 收盘价, 结算日]。"""
    z, out = zipfile.ZipFile(io.BytesIO(blob)), {}
    for ln in z.read(z.namelist()[0]).decode("latin-1").splitlines()[1:]:
        p = ln.split("|")
        if len(p) >= 6 and p[1].upper() in wanted and p[0].isdigit() and p[0] <= until:
            try:
                px = float(p[5])
            except ValueError:
                px = None
            if p[1].upper() not in out or p[0] >= out[p[1].upper()][2]:
                out[p[1].upper()] = [p[2].strip().upper(), px, p[0]]
    return out


def collect_prices(data: Path, filings: list[dict]) -> tuple[dict, list[str]]:
    prices, errors = read_json(data / "prices.json", {}), []
    need: dict[str, set] = {}
    for f in filings:
        need.setdefault(f["period"], set()).update(r["cusip"] for r in f.get("rows") or [])
    changed = False
    for period, cusips in sorted(need.items()):
        todo = cusips - set(prices.get(period, {}))
        if not todo:
            continue
        try:
            got = parse_ftd(sm._get(FTD.format(period[:7].replace("-", ""))).content, todo, period.replace("-", ""))
        except Exception as e:  # noqa: BLE001
            errors.append(f"季末参考价 {period}：{type(e).__name__}")
            continue
        prices.setdefault(period, {}).update({c: got.get(c) for c in todo})
        changed = True
    if changed:
        write_json(data / "prices.json", prices)
    return prices, errors


def focus_prices(root: Path, periods) -> dict[str, dict[str, list]]:
    """仓库里已有的 FTD 重点股表：不联网也能核对金额单位。"""
    out: dict[str, dict[str, list]] = {p: {} for p in periods}
    try:
        lines = (root / "data/macro/free_sources/sec_ftd_focus.csv").read_text(encoding="utf-8").splitlines()
    except OSError:
        return out
    for ln in lines[1:]:
        d, sym, cusip, _, px = ln.split(",")[:5]
        for p in out:
            if p[:7] == d[:7] and d <= p and px and d >= out[p].get(cusip, ["", 0, ""])[2]:
                out[p][cusip] = [sym, float(px), d]
    return out


def ticker_map(prices: dict) -> dict[str, str]:
    out = {}
    for period in sorted(prices):
        out.update({c: v[0] for c, v in prices[period].items() if v and v[0]})
    return out


def adjusted_prices(root: Path, tickers: dict[str, str], need: dict[str, set]) -> dict[str, dict[str, float]]:
    """仓库日 K（Alpaca 复权价）在季度末的收盘，只用来识别拆并股。"""
    want: dict[str, list] = {}
    for p, cs in need.items():
        for c in cs:
            if tickers.get(c):
                want.setdefault(tickers[c], []).append((p, c))
    out: dict[str, dict[str, float]] = {}
    for t, items in want.items():
        names = [t, t.replace(".", "-"), t.replace("/", "-")] + ([t[:-1] + "-" + t[-1]] if len(t) > 3 else [])
        path = next((q for n in names if re.fullmatch(r"[A-Z0-9.\-]+", n) and (q := root / "data/kline" / f"{n}.csv").exists()), None)
        if not path:
            continue
        rows = [ln.split(",") for ln in path.read_text(encoding="utf-8").splitlines()]
        try:
            col = rows[0].index("Close")
        except ValueError:
            continue
        for p, c in items:
            last = next((r for r in reversed(rows[1:]) if r[0] <= p), None)
            if last and last[0] >= p[:8] + "20":                 # 停更的日线不能当季末价
                out.setdefault(p, {})[c] = float(last[col])
    return out


# ---------------------------------------------------------------- PSH 官方资料

MONTHS = ("January", "February", "March", "April", "May", "June", "July", "August", "September", "October", "November", "December")


def parse_psh_page(html: str) -> list[dict]:
    """官方资料页的 PDF 清单。日期用链接前后文字里的日期，取不到留空（上传目录的月份不等于公布日）。"""
    out, seen = [], set()
    for m in re.finditer(r'href="(https://assets\.pershingsquareholdings\.com/[^"]+?\.pdf)(?:#[^"]*)?"', html, re.I):
        url = unescape(m.group(1))
        if url in seen:
            continue
        seen.add(url)
        text = re.sub(r"<[^>]+>", " ", html[max(0, m.start() - 600):m.start()])
        dates = re.findall(r"\b(" + "|".join(x[:3] for x in MONTHS) + r")[a-z]*\.? (\d{1,2}), (20\d\d)\b", text)
        day = f"{dates[-1][2]}-{[x[:3] for x in MONTHS].index(dates[-1][0]) + 1:02d}-{int(dates[-1][1]):02d}" if dates else ""
        name = re.sub(r"[-_.]+", " ", url.rsplit("/", 1)[-1][:-4]).strip()
        kind = "月报" if "fact sheet" in name.lower() else "季度组合回顾" if "portfolio summary" in name.lower() else "其他公告"
        out.append({"url": url, "title": name, "date": day, "kind": kind})
    return out


def parse_fact_sheet(text: str, known: set[str]) -> list[str]:
    """月报的持仓公司名单。必须能和 13F 里的公司名大部分对上才采用，否则返回空，让人看原文。"""
    m = re.search(r"Portfolio Company Holdings.*?\n(.+?)(?=Board of Directors|Corporate Advisors|Company Secretary|Performance)", text, re.S)
    names = [re.sub(r"\s+", " ", x).strip(" •\u2022*") for x in (m.group(1).splitlines() if m else [])]
    names = [x for x in names if 3 < len(x) < 70 and re.search(r"[A-Za-z]{3}", x)]
    hit = [x for x in names if any(core._norm(x)[:7] == k[:7] for k in known)]
    return names if len(names) >= 5 and len(hit) / len(names) >= 0.6 else []


def collect_psh(data: Path, known: set[str]) -> tuple[dict, list[str]]:
    import requests

    old = read_json(data / "psh.json", {"docs": [], "sheets": {}})
    get = lambda u: requests.get(u, headers={"User-Agent": "Mozilla/5.0 (SQRC research)"}, timeout=60)  # noqa: E731
    try:
        r = get(PSH_PAGE)
        r.raise_for_status()
        docs = parse_psh_page(r.text)
        if not docs:
            raise ValueError("清单为空")
    except Exception as e:  # noqa: BLE001
        return old, [f"PSH 官方资料页：{type(e).__name__}"]
    have = {d["url"] for d in docs}
    out = {"docs": docs + [d for d in old["docs"] if d["url"] not in have], "sheets": dict(old["sheets"])}
    for d in [d for d in docs if d["kind"] == "月报"][:2]:
        if d["url"] in out["sheets"]:
            continue
        try:
            from pypdf import PdfReader

            r = get(d["url"])
            r.raise_for_status()
            out["sheets"][d["url"]] = parse_fact_sheet("\n".join(p.extract_text() or "" for p in PdfReader(io.BytesIO(r.content)).pages), known)
        except Exception as e:  # noqa: BLE001
            print(f"[PSH] 月报未解析：{type(e).__name__}")
    if out != old:
        write_json(data / "psh.json", out)
    return out, []
