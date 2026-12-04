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
    wl = open("shared/关注股.txt", encoding="utf-8").read().split()
    tickers += [t.strip().upper() for t in wl if t.strip() and not t.startswith("#")]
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

tickers = list(dict.fromkeys(t for t in tickers if t.replace("^", "").replace(".", "").replace("-", "").isalnum()))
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
