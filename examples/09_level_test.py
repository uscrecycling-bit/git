"""阻力位 / 支撑位有效性检验（S&P 500 成分股，2016 至今）。

方法见 quant_lab/level_test.py：真价位的突破率 vs 平移 ±3%/±5% 的假价位。
真价位突破率显著更低（配对 t 值 < -2）→ 这个价位确实"挡得住"。
注意：股票池是今天的成分股（幸存者偏差）；期权墙因为没有免费历史数据，这里测不了。
"""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from quant_lab import level_test as lt  # noqa: E402
from quant_lab import pro_model as pm  # noqa: E402


def main():
    uni = pm.load_universe()
    px = pm.download_prices(uni["yf"].tolist(), start="2016-01-01")
    rows = []
    for tk in px["Close"].columns:
        d = pd.DataFrame({k: px[k][tk] for k in ("Close", "High", "Low", "Volume")}).dropna()
        if len(d) < 400:
            continue
        for r in lt.test_stock(d):
            r["股票"] = tk
            rows.append(r)
    per = pd.DataFrame(rows)
    summ = lt.summarize(per).sort_values(["方向", "配对t值"])
    print(f"阻力 / 支撑位检验：{per['股票'].nunique()} 只股票，{px['Close'].index[0].date()} ~ {px['Close'].index[-1].date()}")
    print("突破率 = 靠近价位后 10 天内收盘越过价位 1% 的比例；假价位 = 同一价位上下平移 3%、5%\n")
    print("  价位            方向            测试次数  真突破率  假突破率   差值   股票数  配对t值  判断")
    for _, r in summ.iterrows():
        t = r["配对t值"]
        verdict = "✅ 有效（更挡得住）" if t < -2 else ("❌ 反而更容易突破" if t > 2 else "无效")
        print(f"  {r['价位']:<12} {r['方向']:<10} {r['测试次数']:>8} {r['真价位突破率']*100:7.1f}% {r['假价位突破率']*100:7.1f}%"
              f" {r['差值']*100:+6.1f}% {r['股票数']:>6} {t:8.2f}  {verdict}")
    summ.to_csv(ROOT / "backtests" / "results" / "level_test.csv", index=False, encoding="utf-8-sig")
    print("\n提醒：差值是百分点；只检验了价格类价位。不构成投资建议。")


if __name__ == "__main__":
    main()
