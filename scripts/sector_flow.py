"""板块资金榜。观察，正式权重 0。

按 data/sector_map.csv 把个股资金汇总到 11 个行业 ETF。
5 日、20 日只加总窗口里的非月度期权到期日，分子分母一起剔除。
只用共同日期：某天有数据的股票不到 95% 就整天不用，截至日退回最近一个完整日；
窗口里缺任何一天的股票整只不算，保证每天加总的是同一批股票。
缺数据留空，不补 0。不联网，不读密钥。
"""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from quant_lab.option_expiry import expiry_dates  # noqa: E402

FLOW_COLUMNS = ["日期", "成交额", "主动净流入", "大单净买"]
EXTRA_ETFS = ("SMH", "IGV", "XBI", "KRE", "IWM", "QQQ")
WINDOWS = (5, 20)
MIN_COVERAGE = 0.95  # 当天有资金数据的股票占比低于它，这天不用


def load_map(path: Path) -> pd.DataFrame:
    frame = pd.read_csv(path)
    frame["代码"] = frame["代码"].astype(str).str.strip()
    frame["行业ETF"] = frame["行业ETF"].astype(str).str.strip()
    return frame.drop_duplicates("代码")


def read_flow(path: Path, ticker: str, sector: str) -> pd.DataFrame | None:
    if not path.exists():
        return None
    frame = pd.read_csv(path, usecols=lambda name: name in FLOW_COLUMNS)
    if "日期" not in frame.columns:
        return None
    frame["日期"] = pd.to_datetime(frame["日期"], errors="coerce")
    for column in ("成交额", "主动净流入", "大单净买"):
        if column not in frame.columns:
            frame[column] = pd.NA
        frame[column] = pd.to_numeric(frame[column], errors="coerce")
    frame = frame.dropna(subset=["日期"])
    if frame.empty:
        return None
    frame["代码"] = ticker
    frame["板块"] = sector
    return frame


def load_flows(flow_dir: Path, mapping: pd.DataFrame) -> tuple[pd.DataFrame, int]:
    frames = []
    covered = 0
    for row in mapping.itertuples(index=False):
        frame = read_flow(flow_dir / f"{row.代码}.csv", row.代码, row.行业ETF)
        if frame is None:
            continue
        covered += 1
        frames.append(frame)
    if not frames:
        return pd.DataFrame(columns=FLOW_COLUMNS + ["代码", "板块"]), 0
    return pd.concat(frames, ignore_index=True), covered


def common_panel(flows: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Keep the last 20 well-covered days, and only the names present on every one of them."""
    info = {"跳过日期": [], "剔除股票": []}
    if flows.empty:
        return flows, info
    clean = flows.dropna(subset=["大单净买", "主动净流入", "成交额"]).drop_duplicates(["代码", "日期"], keep="last")
    names = flows["代码"].nunique()
    counts = clean.groupby("日期")["代码"].nunique().reindex(sorted(flows["日期"].unique()), fill_value=0)
    good = counts.index[counts >= MIN_COVERAGE * names]
    if not len(good):
        info["剔除股票"] = sorted(flows["代码"].unique())
        return clean.iloc[0:0], info
    days = good[-max(WINDOWS):]
    info["跳过日期"] = [(pd.Timestamp(day).date().isoformat(), int(count)) for day, count in counts.items()
                    if day >= days[0] and day not in days]
    panel = clean.loc[clean["日期"].isin(days)]
    per_name = panel.groupby("代码")["日期"].nunique()
    keep = per_name.index[per_name == len(days)]
    info["剔除股票"] = sorted(set(flows["代码"]) - set(keep))
    return panel.loc[panel["代码"].isin(keep)], info


def _window(dates: list, large: list, active: list, turnover: list, n: int, expiries: set) -> dict:
    empty = {"窗口": n, "保留天数": 0, "剔除到期日": 0, "大单净买": None,
             "主动净流入": None, "成交额": None, "大单占成交额": None}
    if len(dates) < n:
        empty["保留天数"] = None
        return empty
    kept_large, kept_active, kept_turn, dropped = [], [], [], 0
    for day, net, act, turn in zip(dates[-n:], large[-n:], active[-n:], turnover[-n:]):
        if day in expiries:
            dropped += 1
            continue
        if pd.isna(net) or pd.isna(turn):
            continue
        kept_large.append(float(net))
        kept_turn.append(float(turn))
        if not pd.isna(act):
            kept_active.append(float(act))
    if not kept_large:
        empty["剔除到期日"] = dropped
        return empty
    total_net = sum(kept_large)
    total_turn = sum(kept_turn)
    return {
        "窗口": n,
        "保留天数": len(kept_large),
        "剔除到期日": dropped,
        "大单净买": total_net,
        "主动净流入": sum(kept_active) if len(kept_active) == len(kept_large) else None,
        "成交额": total_turn,
        "大单占成交额": total_net / total_turn if total_turn else None,
    }


def _series_windows(frame: pd.DataFrame, expiries: set) -> dict[int, dict]:
    use = frame.sort_values("日期")
    dates = [pd.Timestamp(day).date() for day in use["日期"]]
    return {n: _window(dates, use["大单净买"].tolist(), use["主动净流入"].tolist(),
                       use["成交额"].tolist(), n, expiries) for n in WINDOWS}


def sector_rows(flows: pd.DataFrame, expiries: set, as_of: str, covered: int) -> pd.DataFrame:
    rows = []
    if flows.empty:
        return pd.DataFrame()
    grouped = flows.groupby(["板块", "日期"], as_index=False)[["大单净买", "主动净流入", "成交额"]].sum(min_count=1)
    counts = flows.groupby("板块")["代码"].nunique()
    for sector, part in grouped.groupby("板块"):
        windows = _series_windows(part, expiries)
        row = {"类型": "板块", "代码": sector, "截至": as_of, "覆盖股票数": int(counts[sector]),
               "总覆盖股票数": covered}
        for n, item in windows.items():
            row[f"{n}日大单净买"] = item["大单净买"]
            row[f"{n}日主动净流入"] = item["主动净流入"]
            row[f"{n}日成交额"] = item["成交额"]
            row[f"{n}日大单占成交额"] = item["大单占成交额"]
            row[f"{n}日剔除到期日"] = item["剔除到期日"]
        rows.append(row)
    return pd.DataFrame(rows).sort_values("代码")


def stock_ranks(flows: pd.DataFrame, expiries: set, as_of: str) -> pd.DataFrame:
    rows = []
    if flows.empty:
        return pd.DataFrame()
    for (ticker, sector), part in flows.groupby(["代码", "板块"]):
        item = _series_windows(part, expiries)[20]
        if item["大单净买"] is None:
            continue
        rows.append({"类型": "个股", "代码": ticker, "板块": sector, "截至": as_of,
                     "20日大单净买": item["大单净买"], "20日大单占成交额": item["大单占成交额"],
                     "20日主动净流入": item["主动净流入"], "20日剔除到期日": item["剔除到期日"]})
    return pd.DataFrame(rows)


def top_lists(stocks: pd.DataFrame, n: int = 10) -> tuple[pd.DataFrame, pd.DataFrame]:
    if stocks.empty:
        return stocks, stocks
    ordered = stocks.sort_values("20日大单净买", ascending=False)
    return ordered.head(n), ordered.tail(n).sort_values("20日大单净买")


def _closes(path: Path) -> pd.Series | None:
    if not path.exists():
        return None
    frame = pd.read_csv(path, usecols=["日期", "Close"])
    frame["日期"] = pd.to_datetime(frame["日期"], errors="coerce")
    frame["Close"] = pd.to_numeric(frame["Close"], errors="coerce")
    frame = frame.dropna().sort_values("日期")
    if frame.empty:
        return None
    return frame.set_index("日期")["Close"]


def _ma_side(close: pd.Series, n: int) -> str | None:
    if len(close) < n:
        return None
    average = close.rolling(n).mean().iloc[-1]
    price = close.iloc[-1]
    if pd.isna(average) or pd.isna(price):
        return None
    if price > average:
        return "之上"
    if price < average:
        return "之下"
    return "持平"


def _relative(close: pd.Series, spy: pd.Series, n: int) -> float | None:
    both = pd.concat([close.rename("x"), spy.rename("spy")], axis=1).dropna()
    if len(both) <= n:
        return None
    own = both["x"].iloc[-1] / both["x"].iloc[-1 - n] - 1
    base = both["spy"].iloc[-1] / both["spy"].iloc[-1 - n] - 1
    return float(own - base)


def _closes_at(path: Path, as_of: str) -> pd.Series | None:
    """Closes up to as_of. A file that stops earlier is left out instead of passed off as current."""
    close = _closes(path)
    if close is None or not as_of:
        return None
    close = close.loc[:pd.Timestamp(as_of)]
    return close if len(close) and close.index[-1] == pd.Timestamp(as_of) else None


def etf_rows(kline_dir: Path, sectors: list[str], as_of: str) -> pd.DataFrame:
    spy = _closes_at(kline_dir / "SPY.csv", as_of)
    rows = []
    for symbol in list(sectors) + list(EXTRA_ETFS):
        close = _closes_at(kline_dir / f"{symbol}.csv", as_of)
        row = {"类型": "ETF强弱", "代码": symbol, "截至": as_of, "基准": "SPY",
               "5日相对SPY": None, "20日相对SPY": None, "50日线": None, "200日线": None}
        if close is not None and spy is not None:
            row["5日相对SPY"] = _relative(close, spy, 5)
            row["20日相对SPY"] = _relative(close, spy, 20)
            row["50日线"] = _ma_side(close, 50)
            row["200日线"] = _ma_side(close, 200)
        rows.append(row)
    return pd.DataFrame(rows)


def build(flow_dir: Path, map_path: Path, kline_dir: Path) -> dict:
    mapping = load_map(map_path)
    flows, with_file = load_flows(flow_dir, mapping)
    flows, info = common_panel(flows)
    covered = int(flows["代码"].nunique())
    if flows.empty:
        as_of = ""
        expiries: set = set()
    else:
        as_of_ts = flows["日期"].max()
        as_of = pd.Timestamp(as_of_ts).date().isoformat()
        expiries = expiry_dates(flows["日期"].min().date(), flows["日期"].max().date())
    sectors = sector_rows(flows, expiries, as_of, covered)
    stocks = stock_ranks(flows, expiries, as_of)
    buyers, sellers = top_lists(stocks)
    etfs = etf_rows(kline_dir, sorted(mapping["行业ETF"].unique()), as_of)
    table = pd.concat([sectors, etfs, buyers.assign(名单="净买前10"), sellers.assign(名单="净卖前10")],
                      ignore_index=True, sort=False)
    return {"as_of": as_of, "covered": covered, "with_file": with_file,
            "skipped_days": info["跳过日期"], "dropped_names": info["剔除股票"], "mapped": int(mapping["代码"].nunique()),
            "sectors": sectors, "buyers": buyers, "sellers": sellers, "etfs": etfs, "table": table}


def _text(value) -> str:
    if value is None or (isinstance(value, float) and pd.isna(value)) or pd.isna(value):
        return "—"
    return str(value)


def _yi(value) -> str:
    if value is None or pd.isna(value):
        return "—"
    return f"{float(value) / 1e8:.2f} 亿"


def _pct(value) -> str:
    if value is None or pd.isna(value):
        return "—"
    return f"{float(value):.2%}"


def _gaps(result: dict) -> list[str]:
    lines = []
    if result["skipped_days"]:
        text = "、".join(f"{day}（只有 {count} 只）" for day, count in result["skipped_days"])
        lines += [f"⚠️ 数据不全、没有计入的日期：{text}。", ""]
    if result["dropped_names"]:
        names = result["dropped_names"]
        more = f" 等 {len(names)} 只" if len(names) > 20 else ""
        lines += [f"窗口内缺数据、没有计入的股票：{'、'.join(names[:20])}{more}。", ""]
    return lines


def render(result: dict) -> str:
    lines = [
        f"# 板块资金榜（{result['as_of'] or '无数据'}）",
        "",
        "观察，正式权重 0。5 日和 20 日已剔除月度期权到期日，缺数据留空。不构成投资建议。",
        "",
        f"截至 {result['as_of'] or '—'}。行业映射 {result['mapped']} 只，其中有资金文件 {result['with_file']} 只，"
        f"窗口内每天都有数据、实际计入 {result['covered']} 只。",
        "",
        *_gaps(result),
        "## 11 个板块",
        "",
        "| 板块 | 股票数 | 5日大单净买 | 5日占成交额 | 5日主动净流入 | 20日大单净买 | 20日占成交额 | 20日主动净流入 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    sectors = result["sectors"].to_dict("records")
    if not sectors:
        lines.append("| — | — | — | — | — | — | — | — |")
    else:
        for row in sectors:
            lines.append(
                f"| {row['代码']} | {row['覆盖股票数']} | {_yi(row['5日大单净买'])} | {_pct(row['5日大单占成交额'])} | "
                f"{_yi(row['5日主动净流入'])} | {_yi(row['20日大单净买'])} | {_pct(row['20日大单占成交额'])} | "
                f"{_yi(row['20日主动净流入'])} |"
            )
    lines += ["", "## 相对 SPY 的强弱", "",
              "| 代码 | 5日相对强弱 | 20日相对强弱 | 50日线 | 200日线 |",
              "|---|---:|---:|---|---|"]
    for row in result["etfs"].to_dict("records"):
        lines.append(
            f"| {row['代码']} | {_pct(row['5日相对SPY'])} | {_pct(row['20日相对SPY'])} | "
            f"{_text(row['50日线'])} | {_text(row['200日线'])} |"
        )
    lines += ["", "## 20 日大单净买前 10", "", "| 代码 | 板块 | 20日大单净买 | 占成交额 |", "|---|---|---:|---:|"]
    buyers = result["buyers"].to_dict("records")
    if not buyers:
        lines.append("| — | — | — | — |")
    else:
        for row in buyers:
            lines.append(f"| {row['代码']} | {row['板块']} | {_yi(row['20日大单净买'])} | {_pct(row['20日大单占成交额'])} |")
    lines += ["", "## 20 日大单净卖前 10", "", "| 代码 | 板块 | 20日大单净买 | 占成交额 |", "|---|---|---:|---:|"]
    sellers = result["sellers"].to_dict("records")
    if not sellers:
        lines.append("| — | — | — | — |")
    else:
        for row in sellers:
            lines.append(f"| {row['代码']} | {row['板块']} | {_yi(row['20日大单净买'])} | {_pct(row['20日大单占成交额'])} |")
    lines += ["", "大单净买和主动净流入都不是已确认的机构净流入。", ""]
    return "\n".join(lines)


def write_outputs(result: dict, markdown: Path, csv_path: Path) -> None:
    markdown.parent.mkdir(parents=True, exist_ok=True)
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    markdown.write_text(render(result), encoding="utf-8", newline="\n")
    result["table"].to_csv(csv_path, index=False, lineterminator="\n")


def main() -> int:
    result = build(ROOT / "data/flow", ROOT / "data/sector_map.csv", ROOT / "data/kline")
    write_outputs(result, ROOT / "shared/板块资金榜.md", ROOT / "data/sector_flow.csv")
    print(f"[板块资金榜] 截至 {result['as_of']}，计入 {result['covered']} / {result['mapped']}，跳过 {len(result['skipped_days'])} 天")
    return 0


if __name__ == "__main__":
    sys.exit(main())
