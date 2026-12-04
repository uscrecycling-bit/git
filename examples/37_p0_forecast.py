"""Alpaca SIP direction forecasts and a frozen chronological holdout."""
from __future__ import annotations

import importlib
import os
from pathlib import Path
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "examples"))

from quant_lab import alpaca_data, free_data, news_features, pro_model, scanners
from quant_lab import direction_forecast as df
from quant_lab.data import load_fred


SYMBOLS = ("SPY", "QQQ", "AAPL", "MSFT", "GOOGL", "AMZN", "META", "NVDA", "TSLA")
HORIZONS = (1, 5, 20)
FIRST_TEST, HOLDOUT = "2020-01-01", "2024-01-01"
START = alpaca_data.ALPACA_START.strftime("%Y-%m-%d")
MARKET_FAMILIES = ("市场广度", "信用利差", "广度+信用")


def price_features(close: pd.Series) -> pd.DataFrame:
    close = close.where(close.gt(0))
    daily = np.log(close).diff()
    return pd.DataFrame({
        **{f"过去收益{n}": close.pct_change(n, fill_method=None) for n in (5, 20, 60)},
        **{f"相对均线{n}": close / close.rolling(n).mean() - 1 for n in (50, 200)},
        "过去波动20": daily.rolling(20).std() * np.sqrt(252),
    })


def read_features(path: Path, date: str, columns: list[str]) -> pd.DataFrame:
    frame = pd.read_csv(path, usecols=[date, *columns], parse_dates=[date]).set_index(date)
    return frame.apply(pd.to_numeric, errors="coerce").dropna(how="all")


def per_symbol_inputs(symbol: str, sessions: pd.DatetimeIndex) -> dict[str, pd.DataFrame]:
    families = {}
    flow_file = ROOT / "data" / "flow" / f"{symbol}.csv"
    if flow_file.is_file():
        flows = read_features(flow_file, "日期", ["成交额", "主动净流入", "大单净买", "特大单净买", "场外占比"])
        amount = flows.pop("成交额")
        flows[["主动净流入", "大单净买", "特大单净买"]] = flows[["主动净流入", "大单净买", "特大单净买"]].div(amount.where(amount.gt(0)), axis=0)
        families["资金"] = df.available(flows, sessions, 1, 4)
    options_file = ROOT / "data" / "options_feat" / f"{symbol}.csv"
    if options_file.is_file():
        options = read_features(options_file, "date", ["IV价差", "ATM_IV", "偏斜", "PC_量"])
        families["期权"] = df.available(options, sessions, 2, 10)
    return families


def macro_inputs(sessions: pd.DatetimeIndex) -> pd.DataFrame:
    vix = load_fred("VIXCLS", START).rename("VIX")
    curve = load_fred("T10Y2Y", START).rename("10年-2年")
    liquidity = free_data.liquidity(START)["净流动性"].pct_change(13, fill_method=None).rename("净流动性变化13周")
    return pd.concat([
        df.available(vix.dropna().to_frame(), sessions, 1, 5),
        df.available(curve.dropna().to_frame(), sessions, 1, 5),
        df.available(liquidity.dropna().to_frame(), sessions, 7, 14),
    ], axis=1)


def credit_features(spread: pd.Series, sessions: pd.DatetimeIndex) -> pd.DataFrame:
    aligned = df.available(spread.dropna().rename("Baa利差").to_frame(), sessions, 1, 5)
    return aligned.assign(Baa利差变化20=aligned["Baa利差"].diff(20))


def breadth_features(close: pd.DataFrame, members: pd.DataFrame) -> pd.DataFrame:
    breadth = importlib.import_module("43_breadth_market")
    # A dated snapshot can first affect the following trading session.
    effective = members.sort_index().copy()
    effective.index = effective.index + pd.Timedelta(days=1)
    mask = breadth.member_mask(effective, close.index, close.columns)
    counts = effective["set"].map(len)
    total = counts.reindex(close.index, method="ffill")
    # Include members with no price column when assessing coverage.
    stats = breadth.breadth_series(close, mask)
    coverage = stats["200日覆盖"] * mask.sum(axis=1) / total.where(total.gt(0))
    above = stats["站上200日占比"].where(coverage.ge(0.70) & (close.index <= members.index.max()))
    return pd.DataFrame({"站上200日占比": above, "广度冲洗": above.le(.20).astype(float).where(above.notna())})


def load_breadth(sessions: pd.DatetimeIndex) -> pd.DataFrame:
    members = importlib.import_module("18_honest_eval").load_members()
    if members is None or members.empty:
        raise ValueError("缺少历史成分股名单。")
    history = members.loc[:sessions[-1]].sort_index()
    first = max(0, history.index.searchsorted(sessions[0], side="right") - 1)
    symbols = sorted(set().union(*history["set"].iloc[first:]))
    if not symbols:
        raise ValueError("历史成分股名单没有可用记录。")
    # P0 main pins the source to Alpaca SIP before either download.
    end = (sessions[-1] + pd.Timedelta(days=1)).strftime("%Y-%m-%d")
    panel = pro_model.download_prices(symbols, START, end=end)
    return breadth_features(panel["Close"].reindex(sessions), history)


def optional(name, load):
    try:
        return load()
    except Exception as exc:
        print(f"[{name}] 本次不可用（{type(exc).__name__}）")
        return {}


def make_families(panel, sessions, symbols):
    luk = scanners.luk_signals(panel)
    vcp = scanners.vcp_signals(panel)
    technical = {name: luk[name] for name in ("突破", "EP跳空", "回踩收回", "adr", "vr")}
    technical["VCP突破"] = vcp["VCP突破"]
    technical["相对EMA21"] = panel["Close"] / scanners.ema(panel["Close"], 21) - 1
    technical["日内实体"] = panel["Close"] / panel["Open"] - 1
    aaii_file = ROOT / "data" / "aaii.csv"
    aaii_raw = read_features(aaii_file, "week_ending", ["bullish", "bearish"])
    aaii = df.available((aaii_raw["bullish"] - aaii_raw["bearish"]).to_frame("AAII净看多"), sessions, 2, 10)
    macro = optional("宏观", lambda: macro_inputs(sessions))
    breadth = optional("市场广度", lambda: load_breadth(sessions))
    credit = optional("信用利差", lambda: credit_features(load_fred("BAA10Y", START), sessions))
    market = {}
    if len(breadth):
        market[MARKET_FAMILIES[0]] = breadth
    if len(credit):
        market[MARKET_FAMILIES[1]] = credit
    if len(market) == 2:
        joined = pd.concat(list(market.values()), axis=1)
        market[MARKET_FAMILIES[2]] = joined.where(joined.notna().all(axis=1), axis=0)
    for name, values in market.items():
        print(f"[{name}] 全部列可用 {values.notna().all(axis=1).sum()} / {len(sessions)} 日")
    news = optional("新闻", lambda: news_features.panels(news_features.load(), sessions, symbols))
    fundamental = {}
    if os.getenv("SEC_USER_AGENT"):
        fundamental = optional("SEC财报", lambda: importlib.import_module("19_fundamental_factors").fundamental_panels(
            {"rebal": sessions, "cols": symbols, "raw_close": panel["RawClose"]})[1])
    else:
        print("[SEC财报] 未配置 SEC_USER_AGENT")

    for symbol in symbols:
        family = optional(f"{symbol}资金和期权", lambda: per_symbol_inputs(symbol, sessions))
        family.update(market)
        family["技术形态"] = pd.DataFrame({k: v[symbol].astype(float) for k, v in technical.items()})
        family["情绪"] = aaii.join(pd.DataFrame({k: v[symbol].shift(1) for k, v in news.items()}, index=sessions))
        if len(macro):
            family["宏观"] = macro
        if fundamental:
            family["财报"] = pd.DataFrame({k: v[symbol].shift(1) for k, v in fundamental.items()})
        yield symbol, family


def report(frame: pd.DataFrame, horizon: int) -> None:
    print(f"\n{horizon}日 | 样本数 / 准确率 / 平衡准确率 / Brier / log loss / IC / Rank IC / ΔBrier [95%区块区间]")
    for phase, rows in frame.groupby("phase", sort=False):
        candidates = tuple(col for col in rows if col.endswith(("·单独", "·叠加")))
        for name in df.MODELS[2::-1] + candidates:
            scores = df.metrics(rows, name)
            if not scores:
                continue
            base = f"{name.split('·')[0]}·同期价格" if "·" in name else df.MODELS[0]
            delta = df.brier_delta(rows, name, base, horizon) if name != base else None
            interval = "基准" if delta is None else f"{delta[0]:+.5f} [{delta[1]:+.5f}, {delta[2]:+.5f}]"
            values = " / ".join(f"{x:.4f}" for key, x in scores.items() if key != "n")
            print(f"{phase} {name} | {scores['n']} / {values} / {interval}")
            if name == "广度+信用·叠加":
                delta_up = df.brier_delta(rows, name, "广度+信用·同期上行频率", horizon)
                print(f"{phase} {name} 对同期历史上涨频率 | ΔBrier {delta_up[0]:+.5f} [{delta_up[1]:+.5f}, {delta_up[2]:+.5f}]")
        if phase == "留出":
            for name in df.MODELS:
                s = rows[[name, "up"]].dropna().rename(columns={name: "p"})
                band = pd.cut(s["p"], [0, .2, .4, .6, .8, 1], include_lowest=True)
                for group, values in s.groupby(band, observed=True):
                    print(f"  校准 {name} {group} | n={len(values)} 预测={values['p'].mean():.1%} 实际={values['up'].mean():.1%}")
            for symbol, symbol_rows in rows.groupby("symbol", sort=False):
                for name in df.MODELS:
                    scores = df.metrics(symbol_rows, name)
                    if scores:
                        print(f"  {symbol} {name} | n={scores['n']} Brier={scores['brier']:.5f} 平衡准确率={scores['balanced']:.1%}")
                combined = "广度+信用·叠加"
                if combined in symbol_rows and (scores := df.metrics(symbol_rows, combined)):
                    base = "广度+信用·同期上行频率"
                    delta, lo, hi = df.brier_delta(symbol_rows, combined, base, horizon)
                    print(f"  {symbol} {combined} | n={scores['n']} Brier={scores['brier']:.5f}"
                          f" 对同期历史上涨频率 ΔBrier {delta:+.5f} [{lo:+.5f}, {hi:+.5f}]")


def run(panel: dict[str, pd.DataFrame]) -> None:
    if "SPY" not in panel["Close"] or not panel["Close"]["SPY"].notna().any():
        raise SystemExit("需要完整的 SPY 交易日历。")
    sessions = panel["Close"].index.sort_values()
    if not sessions.is_unique:
        raise SystemExit("行情存在重复交易日。")
    symbols = [symbol for symbol in SYMBOLS if symbol in panel["Close"]]
    panel = {k: v.reindex(index=sessions, columns=symbols) for k, v in panel.items()}
    latest = sessions[-1]
    print(f"Alpaca SIP | 信号截至 {latest:%Y-%m-%d} 美东收盘 | 研究期 2020–2023 | 固定留出集 2024 起")
    print("收益从 t+1 开盘到 t+H+1 开盘。最新概率用当时已到期标签重训，与冻结留出模型分别列示。")
    print("上涨概率 | 逻辑回归 / 20、60 日动量 / 历史上涨频率")
    print("同一行末尾附价格+市场广度+信用利差候选概率，只有两项数据都可用时才计算。")
    results = {h: [] for h in HORIZONS}
    for symbol, families in make_families(panel, sessions, symbols):
        price = price_features(panel["Close"][symbol])
        for horizon in HORIZONS:
            target = df.labels(panel["Open"][symbol], horizon)
            predictions = df.walk_forward(price, families, target, horizon, FIRST_TEST, HOLDOUT)
            if not predictions.empty:
                results[horizon].append(predictions.assign(symbol=symbol))
            market_name = MARKET_FAMILIES[-1]
            combined = {market_name: families[market_name]} if market_name in families else {}
            current = df.predict_block(price, combined, target, latest, sessions[-1:], horizon)
            if current.empty:
                print(f"{symbol:5} {horizon:2}日 | 数据不足")
                continue
            row = current.iloc[0]
            base = " / ".join(f"{row[name]:.1%}" for name in reversed(df.MODELS))
            candidate = row.get("广度+信用·叠加", np.nan)
            extra = f"{candidate:.1%}" if pd.notna(candidate) else "数据不足"
            print(f"{symbol:5} {horizon:2}日 | {base} | 广度+信用 {extra}")
    for symbol in sorted(set(SYMBOLS) - set(symbols)):
        print(f"{symbol} | Alpaca 行情缺失")
    for horizon, parts in results.items():
        if parts:
            report(pd.concat(parts), horizon)
    print("状态：观察。仅给出候选概率及比较，未将候选纳入生产计分。")


def main() -> None:
    os.environ["PRICE_SOURCE"] = "alpaca"
    cache = os.getenv("PRICE_CACHE")
    if not alpaca_data.has_keys() and not (cache and Path(cache).is_file()):
        raise SystemExit("需要 Alpaca SIP 授权或经校验的单源 PRICE_CACHE。")
    today = pd.Timestamp.now(tz=alpaca_data.NY).tz_localize(None).normalize()
    panel = pro_model.download_prices(list(SYMBOLS), START, end=today.strftime("%Y-%m-%d"))
    run({key: frame.loc[frame.index < today] for key, frame in panel.items()})


if __name__ == "__main__":
    main()
