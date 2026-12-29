"""免费期权 / 波动率数据（用户 2026-12-06：“期权数据太少”“全部做”）。在 GitHub Actions 上跑（本地沙箱连不上 Cboe）。

子命令：
  pc_archive   Cboe 历史存档 CSV（2006–2019）：总 / 股票 / 指数 P/C → 并入 data/macro/cboe_pc.csv（已有的每日页面数值优先）
  pc_backfill  Cboe 每日统计页（2019-10-07 起）补缺的日子 → data/macro/cboe_pc.csv（--start/--end，每天约 1 秒）
  vix          Cboe 指数历史：VIX（1990 起）、VIX9D、VIX3M、VVIX、SKEW 收盘 → data/macro/vix_family_long.csv
               （data/macro/vol_family.csv 每天被 macro_report 截成 800 行，长历史另存这里）
  chains       Cboe 延迟期权链（全部到期、全部行权价）→ 每只一行派生汇总 → data/options_chain/<代码>.csv
               未平仓（OCC 上一交易日数）、成交、P/C、60 天内 Call 墙 / Put 墙、近月平值 IV、GEX（做市商 Gamma 敞口近似）。
               另存“空单日历”：主要股票每个到期日的看涨 / 看跌未平仓和成交 → data/options_expiry/<代码>.csv
               只存派生汇总，不存原始期权链（CLAUDE.md 安全规则 4）。
  gex_check    SqueezeMetrics 免费 GEX / DIX：只核对、不保存对方数据（同 dix_check.py 的规矩），写统计到 data/options_chain/GEX核对.json
  all          vix + chains + gex_check（每日）
"""
from __future__ import annotations

import argparse
import io
import json
import re
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import requests

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
MACRO, CHAIN = ROOT / "data/macro", ROOT / "data/options_chain"
HDR = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124 Safari/537.36"}
PC_COLS = ["日期", "总P/C", "股票P/C", "指数P/C", "SPX P/C"]
PC_ARCHIVE = {"总P/C": "totalpc.csv", "股票P/C": "equitypc.csv", "指数P/C": "indexpc.csv"}
PC_ARCHIVE_URL = "https://cdn.cboe.com/resources/options/volume_and_call_put_ratios/"
PC_DAILY_URL = "https://www.cboe.com/us/options/market_statistics/daily/"
PC_LABELS = {"总P/C": "TOTAL PUT/CALL RATIO", "股票P/C": "EQUITY PUT/CALL RATIO",
             "指数P/C": "INDEX PUT/CALL RATIO", "SPX P/C": r"SPX \+ SPXW(?: \+ SPXO)? PUT/CALL RATIO"}
VIX_URL = "https://cdn.cboe.com/api/global/us_indices/daily_prices/{}_History.csv"
VIX_NAMES = ["VIX9D", "VIX", "VIX3M", "VVIX", "SKEW"]
CHAIN_URL = "https://cdn.cboe.com/api/global/delayed_quotes/options/{}.json"
INDEX_ROOTS = {"SPX": "_SPX", "NDX": "_NDX", "RUT": "_RUT", "VIX": "_VIX"}
OCC = re.compile(r"^(?P<root>[A-Z0-9.]+?)(?P<ymd>\d{6})(?P<cp>[CP])(?P<k>\d{8})$")
SM_URL = "https://squeezemetrics.com/monitor/static/DIX.csv"


LAST_ERR: dict = {}


def get(url, headers=None, **kw):
    for i in range(3):
        try:
            r = requests.get(url, headers=headers or HDR, timeout=40, **kw)
            if r.status_code == 200:
                return r
            LAST_ERR.update(code=r.status_code, body=r.text[:120].replace("\n", " "))
            if r.status_code not in (429, 500, 502, 503, 504):
                return None
        except requests.RequestException as e:
            LAST_ERR.update(code=type(e).__name__, body=str(e)[:120])
        time.sleep((20 if LAST_ERR.get("code") == 429 else 3) * (i + 1))
    return None


# ---------- Cboe P/C ----------
def parse_pc_archive(text: str) -> pd.Series:
    """Cboe 存档 CSV：前面几行是说明，表头行含 DATE 和 P/C；日期 m/d/Y。返回 P/C 比（按日期）。"""
    lines = text.splitlines()
    head = next(i for i, ln in enumerate(lines) if "DATE" in ln.upper() and "P/C" in ln.upper())
    df = pd.read_csv(io.StringIO("\n".join(lines[head:])))
    df.columns = [c.strip() for c in df.columns]
    date_col = next(c for c in df.columns if "DATE" in c.upper())
    pc_col = next(c for c in df.columns if "P/C" in c.upper())
    s = pd.Series(pd.to_numeric(df[pc_col], errors="coerce").to_numpy(),
                  index=pd.to_datetime(df[date_col], errors="coerce", format="mixed"))
    s = s[s.index.notna() & s.notna() & (s > 0)]
    return s[~s.index.duplicated(keep="last")].sort_index()


def parse_pc_day(html: str) -> dict:
    text = re.sub(r"\s+", " ", re.sub(r"<[^>]+>", " ", html))
    out = {}
    for k, label in PC_LABELS.items():
        m = re.search((label if k == "SPX P/C" else re.escape(label)) + r"\s+([0-9]*\.[0-9]+)", text)
        if m:
            out[k] = float(m.group(1))
    return out


def merge_pc(new: pd.DataFrame, path: Path = MACRO / "cboe_pc.csv", prefer_old: bool = True) -> pd.DataFrame:
    """按日期合并；prefer_old=True 时已有数值优先（每日页面比存档更新、含 SPX）。"""
    old = pd.read_csv(path, dtype={"日期": str}) if path.is_file() else pd.DataFrame(columns=PC_COLS)
    a, b = old.set_index("日期"), new.set_index("日期")
    out = a.combine_first(b) if prefer_old else b.combine_first(a)
    out = out.reindex(columns=PC_COLS[1:]).sort_index()
    out.index.name = "日期"
    path.parent.mkdir(parents=True, exist_ok=True)
    out.reset_index().to_csv(path, index=False)
    return out


def pc_archive():
    cols = {}
    for k, f in PC_ARCHIVE.items():
        r = get(PC_ARCHIVE_URL + f)
        if r is None:
            print(f"[P/C 存档] {f} 取不到")
            continue
        cols[k] = parse_pc_archive(r.text)
        print(f"[P/C 存档] {k}：{len(cols[k])} 天，{cols[k].index.min():%Y-%m-%d} 至 {cols[k].index.max():%Y-%m-%d}")
    if not cols:
        raise SystemExit("Cboe 存档全部取不到")
    df = pd.DataFrame(cols)
    df.index = df.index.strftime("%Y-%m-%d")
    out = merge_pc(df.rename_axis("日期").reset_index())
    print(f"[P/C] 合并后 {len(out)} 天：{out.index.min()} 至 {out.index.max()}")


def pc_backfill(start: str, end: str | None):
    path = MACRO / "cboe_pc.csv"
    have = set(pd.read_csv(path, dtype={"日期": str})["日期"]) if path.is_file() else set()
    days = [d.strftime("%Y-%m-%d") for d in pd.bdate_range(start, end or pd.Timestamp.today().normalize() - pd.Timedelta(days=1))]
    todo = [d for d in days if d not in have]
    print(f"[P/C 回补] 需要 {len(todo)} 天（{start} 起，已有 {len(have)} 天）")
    rows = []
    for i, d in enumerate(todo, 1):
        r = get(PC_DAILY_URL, params={"dt": d})
        rec = parse_pc_day(r.text) if r is not None else {}
        if "总P/C" in rec:
            rows.append({"日期": d, **rec})
        if i % 100 == 0 or i == len(todo):
            print(f"[P/C 回补] {i}/{len(todo)}，取到 {len(rows)}", flush=True)
            if rows:
                merge_pc(pd.DataFrame(rows), prefer_old=False)
                rows = []
        time.sleep(0.5)


# ---------- VIX 家族 ----------
def parse_index_history(text: str) -> pd.Series:
    df = pd.read_csv(io.StringIO(text))
    df.columns = [c.strip().upper() for c in df.columns]
    val = "CLOSE" if "CLOSE" in df.columns else df.columns[-1]
    s = pd.Series(pd.to_numeric(df[val], errors="coerce").to_numpy(),
                  index=pd.to_datetime(df[df.columns[0]], errors="coerce", format="mixed"))
    s = s[s.index.notna() & s.notna()]
    return s[~s.index.duplicated(keep="last")].sort_index()


def vix():
    cols = {}
    for n in VIX_NAMES:
        r = get(VIX_URL.format(n))
        if r is None:
            print(f"[VIX] {n} 取不到")
            continue
        cols[n] = parse_index_history(r.text)
        print(f"[VIX] {n}：{len(cols[n])} 天，{cols[n].index.min():%Y-%m-%d} 起")
    if not cols:
        print("[VIX] 全部取不到，保留旧文件")
        return
    path = MACRO / "vix_family_long.csv"
    new = pd.DataFrame(cols)
    if path.is_file():
        old = pd.read_csv(path, index_col=0, parse_dates=True)
        new = new.combine_first(old)
    new = new.reindex(columns=[c for c in VIX_NAMES if c in new.columns]).sort_index()
    new.index.name = "DATE"
    new.round(3).to_csv(path)


# ---------- Cboe 期权链 → 派生汇总 ----------
def summarize_chain(js: dict, max_days: int = 60) -> dict | None:
    """一只股票的期权链 → 一行派生汇总。GEX = Σ gamma × 未平仓 × 100 × 现价² × 1%（看涨 +、看跌 −），单位：美元 / 每涨 1%。"""
    d = js.get("data") or {}
    px = d.get("current_price") or d.get("close")
    opts = d.get("options") or []
    if not px or not opts:
        return None
    rows = []
    for o in opts:
        m = OCC.match(str(o.get("option", "")))
        if not m:
            continue
        rows.append({"cp": m["cp"], "exp": pd.Timestamp("20" + m["ymd"]), "k": int(m["k"]) / 1000,
                     "oi": float(o.get("open_interest") or 0), "vol": float(o.get("volume") or 0),
                     "iv": float(o.get("iv") or np.nan), "gamma": float(o.get("gamma") or 0)})
    if not rows:
        return None
    c = pd.DataFrame(rows)
    asof = pd.Timestamp(str(js.get("timestamp", ""))[:10] or pd.Timestamp.today().date())
    if asof.weekday() >= 5:  # 周末抓到的是周五收盘后的链
        asof -= pd.Timedelta(days=asof.weekday() - 4)
    c["days"] = (c["exp"] - asof).dt.days
    c = c[c["days"] >= 0]
    call, put = c[c.cp == "C"], c[c.cp == "P"]
    near = c[c["days"] <= max_days]
    cw = near[(near.cp == "C") & (near.k >= px)].groupby("k")["oi"].sum()
    pw = near[(near.cp == "P") & (near.k <= px)].groupby("k")["oi"].sum()
    iv_pool = c[(c["days"] >= 7) & c["iv"].gt(0)]
    atm_iv = np.nan
    if len(iv_pool):
        e = iv_pool.loc[(iv_pool["days"] - 30).abs().idxmin(), "exp"]
        sub = iv_pool[iv_pool.exp == e]
        atm_iv = float(sub.loc[(sub.k - px).abs() <= (sub.k - px).abs().min() + 1e-9, "iv"].mean())
    sign = np.where(c.cp == "C", 1.0, -1.0)
    gex = float((sign * c["gamma"] * c["oi"] * 100 * px * px * 0.01).sum())
    coi, poi = float(call.oi.sum()), float(put.oi.sum())
    cv, pv = float(call.vol.sum()), float(put.vol.sum())
    return {"日期": asof.strftime("%Y-%m-%d"), "现价": round(float(px), 4),
            "看涨未平仓": coi, "看跌未平仓": poi, "PC未平仓": round(poi / coi, 4) if coi else np.nan,
            "看涨成交": cv, "看跌成交": pv, "PC成交": round(pv / cv, 4) if cv else np.nan,
            "Call墙": float(cw.idxmax()) if len(cw) and cw.max() > 0 else np.nan,
            "Put墙": float(pw.idxmax()) if len(pw) and pw.max() > 0 else np.nan,
            "近月平值IV": round(atm_iv, 4) if np.isfinite(atm_iv) else np.nan,
            "GEX": round(gex), "合约数": int(len(c))}


def chain_tickers() -> list[str]:
    import flow_backfill as fb
    names = list(fb.default_tickers())
    for f in ("focus.txt", "watchlist.txt"):
        p = ROOT / f
        if p.is_file():
            names += [ln.split("#")[0].strip().upper() for ln in p.read_text(encoding="utf-8").splitlines()]
    names = [n for n in dict.fromkeys(names) if n and re.fullmatch(r"[A-Z][A-Z0-9.\-]{0,9}", n)]
    return names + [k for k in INDEX_ROOTS if k not in names]


# 空单日历：每个到期日还留着多少 Put / Call。过去的补不回来，所以每天存一份。
EXPIRY_NAMES = ["SPY", "QQQ", "IWM", "SPX", "NDX", "VIX", "SMH", "TSLA", "NVDA", "AMD", "MU", "AVGO", "GOOGL", "META", "AMZN",
                "AAPL", "MSFT", "SPCX", "VST"]


def expiry_table(js: dict) -> pd.DataFrame:
    """一只股票的期权链 → 每个到期日一行：看涨 / 看跌的未平仓和当日成交。未平仓是 OCC 上一交易日的数。"""
    day = pd.to_datetime(str(js.get("timestamp") or "")[:10], errors="coerce")
    rows = []
    for o in (js.get("data") or {}).get("options") or []:
        m = OCC.match(str(o.get("option", "")))
        if m:
            rows.append(("20" + m["ymd"], m["cp"], float(o.get("open_interest") or 0), float(o.get("volume") or 0)))
    cols = ["日期", "到期日", "看涨未平仓", "看跌未平仓", "看涨成交", "看跌成交"]
    if not rows or pd.isna(day):
        return pd.DataFrame(columns=cols)
    if day.weekday() >= 5:  # 和 summarize_chain 同口径：周末抓到的算周五
        day -= pd.Timedelta(days=day.weekday() - 4)
    c = pd.DataFrame(rows, columns=["exp", "cp", "oi", "vol"])
    c["exp"] = pd.to_datetime(c["exp"], format="%Y%m%d")
    c = c[c["exp"] >= day]
    g = c.pivot_table(index="exp", columns="cp", values=["oi", "vol"], aggfunc="sum", fill_value=0)
    pick = lambda k, cp: g[(k, cp)] if (k, cp) in g.columns else pd.Series(0.0, index=g.index)  # noqa: E731
    out = pd.DataFrame({"看涨未平仓": pick("oi", "C"), "看跌未平仓": pick("oi", "P"),
                        "看涨成交": pick("vol", "C"), "看跌成交": pick("vol", "P")}).astype("int64")
    out.insert(0, "到期日", g.index.strftime("%Y-%m-%d"))
    out.insert(0, "日期", day.strftime("%Y-%m-%d"))
    return out.reset_index(drop=True)[cols]


def save_expiries(ticker: str, js: dict) -> int:
    new = expiry_table(js)
    if new.empty:
        return 0
    folder = CHAIN.parent / "options_expiry"
    folder.mkdir(parents=True, exist_ok=True)
    p = folder / f"{ticker}.csv"
    if p.is_file():
        old = pd.read_csv(p, dtype={"日期": str, "到期日": str})
        new = pd.concat([old[old["日期"] != new["日期"].iloc[0]], new], ignore_index=True)  # 同一天重跑就换成最新的
    new.sort_values(["日期", "到期日"]).to_csv(p, index=False)
    return len(new)


def chains(tickers: list[str] | None = None):
    CHAIN.mkdir(parents=True, exist_ok=True)
    ok = miss = 0
    why: dict = {}
    dates: dict = {}
    hdr = dict(HDR, Accept="application/json, text/plain, */*", Referer="https://www.cboe.com/", Origin="https://www.cboe.com")
    for t in tickers or chain_tickers():
        sym = INDEX_ROOTS.get(t, t.replace("-", "."))
        LAST_ERR.clear()
        r = get(CHAIN_URL.format(sym) + f"?_={int(time.time())}", headers=hdr)  # 绕过 CDN 旧缓存
        rec = None
        if r is not None:
            try:
                js = r.json()
                rec = summarize_chain(js)
                if rec is not None and t in EXPIRY_NAMES:
                    try:
                        save_expiries(t, js)
                    except Exception as e:  # noqa: BLE001 - 日历出错不影响原来的每日汇总
                        print(f"[空单日历] {t} 失败：{type(e).__name__}")
                if rec is None:
                    LAST_ERR.update(code="空链", body=r.text[:120])
            except ValueError:
                LAST_ERR.update(code="非JSON", body=r.text[:120])
        if rec is None:
            miss += 1
            k = str(LAST_ERR.get("code"))
            if k not in why:
                why[k] = f"{t}: {LAST_ERR.get('body', '')}"
            why[k + "#"] = why.get(k + "#", 0) + 1
            continue
        p = CHAIN / f"{t}.csv"
        old = pd.read_csv(p, dtype={"日期": str}) if p.is_file() else pd.DataFrame()
        pd.concat([old, pd.DataFrame([rec])], ignore_index=True).drop_duplicates("日期", keep="last") \
            .sort_values("日期").to_csv(p, index=False)
        ok += 1
        dates[rec["日期"]] = dates.get(rec["日期"], 0) + 1
        time.sleep(0.4)
    print(f"[期权链] 成功 {ok} 只，没取到 {miss} 只；数据日期分布 {dict(sorted(dates.items()))}")
    for k, v in why.items():
        print(f"  [期权链 原因] {k}: {v}")


# ---------- SqueezeMetrics GEX（只核对） ----------
def gex_check():
    r = get(SM_URL)
    res = {"核对日": str(pd.Timestamp.today().date())}
    if r is None:
        res["状态"] = "取不到"
    else:
        sm = pd.read_csv(io.StringIO(r.text), parse_dates=["date"]).set_index("date")
        res.update({"SqueezeMetrics GEX 起止": f"{sm.index.min():%Y-%m-%d} ~ {sm.index.max():%Y-%m-%d}",
                    "天数": int(sm["gex"].notna().sum())})
        p = CHAIN / "SPX.csv"
        if p.is_file():
            ours = pd.read_csv(p, index_col="日期", parse_dates=True)["GEX"]
            m = pd.concat([ours, sm["gex"]], axis=1, join="inner").dropna()
            res["重合天数"] = int(len(m))
            if len(m) >= 20:
                res["水平相关"] = round(float(m.iloc[:, 0].corr(m.iloc[:, 1])), 3)
    CHAIN.mkdir(parents=True, exist_ok=True)
    (CHAIN / "GEX核对.json").write_text(json.dumps(res, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print("[GEX 核对]", res)


def load_sm_gex() -> pd.DataFrame:
    """研究用：按需下载 SqueezeMetrics GEX / DIX（2011 起），只在内存里用，不保存进仓库。"""
    r = get(SM_URL)
    if r is None:
        raise RuntimeError("取不到 SqueezeMetrics")
    return pd.read_csv(io.StringIO(r.text), parse_dates=["date"]).set_index("date")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["pc_archive", "pc_backfill", "vix", "chains", "gex_check", "all"])
    ap.add_argument("--start", default="2019-10-07")
    ap.add_argument("--end")
    ap.add_argument("tickers", nargs="*")
    a = ap.parse_args()
    if a.cmd == "pc_archive":
        pc_archive()
    elif a.cmd == "pc_backfill":
        pc_backfill(a.start, a.end)
    elif a.cmd == "vix":
        vix()
    elif a.cmd == "chains":
        chains(a.tickers or None)
    elif a.cmd == "gex_check":
        gex_check()
    else:
        for f in (vix, lambda: chains(a.tickers or None), gex_check):
            try:
                f()
            except Exception as e:  # noqa: BLE001
                print(f"[{getattr(f, '__name__', 'chains')}] 失败：{type(e).__name__}: {e}")


if __name__ == "__main__":
    main()
