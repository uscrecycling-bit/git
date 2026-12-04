"""Publish the latest completed US session's P0 probability forecasts."""
from __future__ import annotations

import os
from pathlib import Path
import sys

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from quant_lab import alpaca_data, pro_model
from quant_lab import direction_forecast as df


DEST = ROOT / "shared" / "方向预测日报.md"


def completed_session(calendar: list[dict], now: pd.Timestamp) -> pd.Timestamp:
    if not isinstance(calendar, list):
        raise ValueError("Alpaca 交易日历响应格式错误。")
    eligible = []
    for item in calendar:
        day = pd.Timestamp(item["date"])
        close = pd.Timestamp(f"{item['date']} {item['close']}", tz=alpaca_data.NY)
        if close + pd.Timedelta(minutes=16) <= now:
            eligible.append(day)
    if not eligible:
        raise ValueError("Alpaca 交易日历没有返回已收盘的交易日。")
    return max(eligible)


def report(panel: dict[str, pd.DataFrame], session: pd.Timestamp) -> str:
    closes = panel["Close"].loc[:session].sort_index().reindex(columns=df.SYMBOLS)
    if session not in closes.index or not closes.loc[session].gt(0).any():
        raise ValueError(f"Alpaca SIP 缺少 {session:%Y-%m-%d} 的收盘日线。")
    opens = panel["Open"].reindex_like(closes)
    header = [f"# 方向预测日报 · {session:%Y-%m-%d} 美东收盘", "",
              "行情来源为 Alpaca SIP。上涨指从下一交易日开盘入场，持有对应交易日后开盘退出时收益为正。",
              "", "每格依次为 **价格模型 / 20、60 日动量 / 历史上涨频率**。",
              "首轮留出期中，价格模型在 1、5、20 日的整体 Brier 误差均高于历史上涨频率，候选概率仍处于观察状态。[Alpaca 样本外成绩](../backtests/results/37_p0_forecast.txt)",
              "", "| 标的 | 1 日 | 5 日 | 20 日 |", "|---|---:|---:|---:|"]
    rows = []
    at_least_one = False
    for symbol in df.SYMBOLS:
        price = df.price_features(closes[symbol])
        cells = []
        for horizon in df.HORIZONS:
            target = df.labels(opens[symbol], horizon)
            forecast = df.latest_probabilities(price, target, horizon)
            if forecast.notna().all():
                cells.append(" / ".join(f"{forecast[name]:.1%}" for name in reversed(df.MODELS)))
                at_least_one = True
            else:
                cells.append("数据不足")
        rows.append(f"| {symbol} | " + " | ".join(cells) + " |")
    if not at_least_one:
        raise ValueError("本交易日没有可用的预测。")
    links = ["", "[SPY 回撤与波动预测](大盘预测.md) · [W3Data 信号](W3Data信号.md)"]
    return "\n".join(header + rows + links) + "\n"


def main() -> None:
    if not alpaca_data.has_keys():
        raise SystemExit("方向预测日报需要 Alpaca SIP 授权。")
    os.environ["PRICE_SOURCE"] = "alpaca"
    now = pd.Timestamp.now(tz=alpaca_data.NY)
    start = (now - pd.Timedelta(days=10)).strftime("%Y-%m-%d")
    session = completed_session(alpaca_data.market_calendar(start, now.strftime("%Y-%m-%d")), now)
    # Holidays and early manual reruns leave the last published session intact.
    heading = f"# 方向预测日报 · {session:%Y-%m-%d} 美东收盘\n"
    if DEST.is_file() and DEST.read_text(encoding="utf-8").startswith(heading):
        print(f"{session:%Y-%m-%d} 已发布。")
        return
    panel = pro_model.download_prices(list(df.SYMBOLS), alpaca_data.ALPACA_START.strftime("%Y-%m-%d"), use_cache=False)
    content = report(panel, session)
    DEST.write_text(content, encoding="utf-8")
    print(f"已生成 {DEST.name}，行情截至 {session:%Y-%m-%d} 美东收盘。")


if __name__ == "__main__":
    main()
