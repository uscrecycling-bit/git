"""期权数据积累（Muse 任务单，用户 2026-12-03 批准）：每个交易日收盘后，用免费源采集核心池期权衍生量，
只存汇总、不存原始全链 → data/options_daily/<日期>.csv；缺采写进 shared/期权采集日志.md。
只攒数据、不下结论；期权信号验真前只作观察，不进任何打分。"""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from quant_lab import scanners as sc  # noqa: E402

CORE = ["TSLA", "NVDA", "META", "GOOGL", "SPCX", "SPY", "QQQ"]
FIELDS = ["日期", "代码", "收盘", "GEX", "翻转位", "call墙", "put墙", "ATM_IV", "call_OI", "put_OI", "PC_OI", "认购认沽量比", "问题"]


def main():
    sys.path.insert(0, str(ROOT / "scripts"))
    import scanners as sx  # 复用雅虎期权链读取

    import yfinance as yf

    rows, miss = [], []
    today = pd.Timestamp.now(tz="America/New_York").strftime("%Y-%m-%d")
    for t in CORE:
        try:
            h = yf.Ticker(t).history(period="5d", auto_adjust=False)
            spot, prev = float(h["Close"].iloc[-1]), float(h["Close"].iloc[-2])
            day = h.index[-1].strftime("%Y-%m-%d")
            m = sc.gamma_metrics(sx.yahoo_chain(t), spot, prev)
            if m.get("问题") and "GEX" not in m:
                miss.append(f"{t}：{m['问题']}")
            rows.append({"日期": day, "代码": t, "收盘": round(spot, 2), **{k: m.get(k) for k in FIELDS[3:]}})
        except Exception as e:  # noqa: BLE001
            miss.append(f"{t}：{str(e)[:100]}")
    out = ROOT / "data" / "options_daily"
    out.mkdir(parents=True, exist_ok=True)
    d = pd.DataFrame(rows, columns=FIELDS)
    day = d["日期"].max() if len(d) else today
    ok = d["GEX"].notna().sum() if len(d) else 0
    if ok == 0:
        print("全部无效（多半是收盘后抓取，雅虎 OI 已清零），不写文件，只记日志")
    else:
        d.round(4).to_csv(out / f"{day}.csv", index=False)
    log = ROOT / "shared" / "期权采集日志.md"
    if not log.exists():
        log.write_text("# 期权数据采集日志（缺采、字段变更都记在这里）\n\n字段：" + "、".join(FIELDS) + "\n来源：雅虎免费期权链（收盘后，45 天内到期）。\n\n", encoding="utf-8")
    with open(log, "a", encoding="utf-8") as f:
        f.write(f"- {day}：采集 {len(rows) - len(miss)}/{len(CORE)} 只" + ("；缺采/异常：" + "；".join(miss) if miss else "，无缺采") + "\n")
    print(d.to_string(index=False))
    print("缺采：", miss or "无")


if __name__ == "__main__":
    main()
