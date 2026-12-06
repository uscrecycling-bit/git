"""预取价格面板到本地缓存，供无网环境（如 Codex 云端的 agent 阶段）离线训练。

用法：python scripts/prefetch_prices.py [输出路径] [起始日期]
股票池 = P0 固定池 + 关注股 + 当前 S&P 500 成分（含能取到的历史成分）。
缓存只在本机，不提交（*.pkl 已在 .gitignore）。
"""
import os
import sys
from tempfile import NamedTemporaryFile

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import pandas as pd

from quant_lab.pro_model import download_prices, price_source

OUT = sys.argv[1] if len(sys.argv) > 1 else "data_cache/prices.pkl"
START = sys.argv[2] if len(sys.argv) > 2 else "2005-01-01"
P0 = ["SPY", "QQQ", "IWM", "DIA", "AAPL", "MSFT", "GOOGL", "AMZN", "META", "NVDA", "TSLA",
      "XLK", "XLF", "XLE", "XLV", "XLY", "XLP", "XLI", "XLU", "XLB", "XLRE", "XLC",
      "TLT", "HYG", "GLD", "^VIX"]

tickers = list(P0)
os.makedirs(os.path.dirname(OUT) or ".", exist_ok=True)
try:
    # 每行一个代码，# 后面是注释（之前整篇 split 会把注释里的词当成代码）
    for line in open("shared/关注股.txt", encoding="utf-8"):
        code = line.split("#", 1)[0].strip().upper()
        if code:
            tickers.append(code)
except FileNotFoundError:
    pass
try:
    import importlib.util
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    spec = importlib.util.spec_from_file_location("he", os.path.join(root, "examples", "18_honest_eval.py"))
    he = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(he)
    members = he.load_members()
    if members is not None:
        pd.to_pickle(members, os.path.join(os.path.dirname(OUT) or ".", "members.pkl"))
        first = max(0, members.index.searchsorted(pd.Timestamp(START), side="right") - 1)
        tickers += sorted(set().union(*members["set"].iloc[first:]))
except Exception as e:  # 成分股取不到时只用固定池
    print("[预取] 成分股列表不可用：", e)

import re as _re

# 只留合法美股代码（ASCII 大写字母 / 数字 / . / -）：之前 isalnum() 会放过中文词（如“扫描”“这里”），Alpaca 整批 400。
# Alpaca 没有指数（^VIX 等），alpaca / alpaca_spliced 来源时去掉 ^ 开头的代码。
_alp = price_source().startswith("alpaca")
tickers = list(dict.fromkeys(t for t in tickers if _re.fullmatch(r"\^?[A-Z][A-Z0-9.\-]{0,9}", str(t)) and not (_alp and str(t).startswith("^"))))

# 扩大股票池（PREFETCH_BROAD=3000）：在 S&P 历史成分之外，按近一年日均成交额补足到 N 只美股普通股。
# 补进来的是“现在仍在交易”的股票 → 有幸存者偏差；名单另存 broad_universe.csv，回测时可区分。
BROAD = int(os.getenv("PREFETCH_BROAD", "0") or 0)
if BROAD > len(tickers):
    try:
        from quant_lab import alpaca_data as ad

        listing = ad.assets()
        have = set(tickers)
        symbols = [s for s in listing["symbol"] if s.replace(".", "-") not in have]
        recent_start = (pd.Timestamp.now() - pd.DateOffset(years=1)).strftime("%Y-%m-%d")
        dollar = {}
        for i in range(0, len(symbols), 200):  # 分批，单批失败不影响其他
            try:
                recent = ad.bars(symbols[i:i + 200], recent_start, timeframe="1Day", adjustment="raw")
            except Exception as e:  # noqa: BLE001
                print("[预取] 成交额批次失败：", type(e).__name__)
                continue
            for s, d in recent.items():
                if len(d) >= 120 and float(d["Close"].iloc[-1]) >= 5:
                    dollar[s] = float((d["Close"] * d["Volume"]).median())
        dollar = pd.Series(dollar, dtype=float)
        extra = [s.replace(".", "-") for s in dollar.sort_values(ascending=False).index[: BROAD - len(tickers)]]
        tickers += extra
        pd.DataFrame({"ticker": extra, "median_dollar_volume": [round(dollar[s.replace("-", ".")] if s.replace("-", ".") in dollar else dollar.get(s, float("nan"))) for s in extra]}).to_csv(
            os.path.join(os.path.dirname(OUT) or ".", "broad_universe.csv"), index=False)
        print(f"[预取] 扩大股票池：按成交额补 {len(extra)} 只（股价 ≥5，近一年 ≥120 个交易日）")
    except Exception as e:  # noqa: BLE001  扩池失败时照常用 S&P 历史成分
        print("[预取] 扩大股票池失败：", type(e).__name__, e)

# 补退市股（PREFETCH_DELISTED=N）：Alpaca 已退市的美股普通股，按 START 以来的月度成交额挑最活跃的 N 只。
# 目的：减少幸存者偏差（只用现存股票会高估策略）。条件：≥12 个月数据、月成交额中位数 ≥ 2000 万美元、股价中位数 ≥ 5。
# 注意：退市后代码可能被新公司重用——仍在交易的代码已排除；名单另存 delisted_universe.csv，回测时可区分或剔除。
DELISTED = int(os.getenv("PREFETCH_DELISTED", "0") or 0)
if DELISTED > 0:
    try:
        from quant_lab import alpaca_data as ad

        dead = ad.assets(status="inactive")
        have = set(tickers)
        symbols = [s for s in dead["symbol"] if s.replace(".", "-") not in have]
        stats = {}
        for i in range(0, len(symbols), 200):
            try:
                monthly = ad.bars(symbols[i:i + 200], START, timeframe="1Month", adjustment="raw")
            except Exception as e:  # noqa: BLE001
                print("[预取] 退市股批次失败：", type(e).__name__)
                continue
            for s, d in monthly.items():
                if len(d) >= 12 and float(d["Close"].median()) >= 5:
                    dv = float((d["Close"] * d["Volume"]).median())
                    if dv >= 2e7:
                        stats[s] = (dv, str(d.index.max().date()))
        ranked = sorted(stats, key=lambda s: -stats[s][0])[:DELISTED]
        extra = [s.replace(".", "-") for s in ranked]
        tickers += extra
        pd.DataFrame({"ticker": extra,
                      "median_monthly_dollar_volume": [round(stats[s][0]) for s in ranked],
                      "last_bar": [stats[s][1] for s in ranked]}).to_csv(
            os.path.join(os.path.dirname(OUT) or ".", "delisted_universe.csv"), index=False)
        print(f"[预取] 补退市股 {len(extra)} 只（候选 {len(symbols)}，合格 {len(stats)}）")
    except Exception as e:  # noqa: BLE001
        print("[预取] 补退市股失败：", type(e).__name__, e)

print(f"[预取] {len(tickers)} 只，{START} 起")
source = price_source()
panel = download_prices(tickers, START, use_cache=False)
metadata = {
    "version": 1,
    "source": source,
    "feed": "SIP" if source.startswith("alpaca") else None,
    "adjustment": "splits_and_dividends",
    "requested_start": START,
    "first_session": panel["Close"].index.min(),
    "last_session": panel["Close"].index.max(),
}
with NamedTemporaryFile(dir=os.path.dirname(OUT) or ".", delete=False) as temporary:
    temporary_path = temporary.name
try:
    pd.to_pickle({"metadata": metadata, "prices": panel}, temporary_path)
    os.replace(temporary_path, OUT)
finally:
    if os.path.exists(temporary_path):
        os.unlink(temporary_path)
print(f"[预取] 写入 {OUT}：{panel['Close'].shape}")
