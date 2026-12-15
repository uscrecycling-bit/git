"""Evaluate split-flow candidates against the current large-order flow baseline."""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from quant_lab import split_flow_study as study  # noqa: E402


def _sha(path: Path) -> str:
    h = hashlib.sha256()
    if path.is_file():
        files = [path]
    else:
        files = sorted(path.glob("*.csv"))
    for item in files:
        h.update(item.name.encode())
        with item.open("rb") as f:
            for chunk in iter(lambda: f.read(1 << 20), b""):
                h.update(chunk)
    return h.hexdigest()


def _flows(folder: Path) -> pd.DataFrame:
    frames = []
    for path in sorted(folder.glob("*.csv")):
        try:
            x = pd.read_csv(path)
        except (OSError, pd.errors.ParserError, UnicodeDecodeError):
            continue
        required = {"日期", "大单净买", "拆单净买", "成交额"}
        if not required.issubset(x.columns):
            continue
        x = x.rename(columns={"日期": "date"})
        x["date"] = pd.to_datetime(x["date"], errors="coerce")
        x["ticker"] = path.stem.upper()
        frames.append(x[["date", "ticker", "大单净买", "拆单净买", "成交额"]])
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame(
        columns=["date", "ticker", "大单净买", "拆单净买", "成交额"])


def _fmt(value: float, pct: bool = False) -> str:
    return f"{value:+.3%}" if pct and np.isfinite(value) else f"{value:+.4f}" if np.isfinite(value) else "—"


def _report(factors: pd.DataFrame, prices: pd.DataFrame, flow: pd.DataFrame,
            snapshots: dict[str, str]) -> str:
    if factors.empty:
        return "# 拆单资金研究（任务 41）\n\n数据不足：无可用资金特征。候选观察、正式 0 票。\n"
    factors = factors.dropna(subset=list(study.FACTORS))
    tickers = sorted(set(factors.ticker) & set(prices.columns))
    returns = study.forward_excess(prices[tickers], horizon=study.HORIZON)
    ret_long = returns.rename_axis(index="date", columns="ticker").stack().rename("excess").reset_index()
    panel = factors.merge(ret_long, on=["date", "ticker"], how="inner")
    eligible_dates = pd.DatetimeIndex(panel.loc[panel[list(study.FACTORS)].notna().all(axis=1), "date"].unique()).sort_values()
    if len(eligible_dates) < 20:
        return ("# 拆单资金研究（任务 41）\n\n"
                f"数据不足：只有 {len(eligible_dates)} 个有效特征日期，无法建立发现期与验证期。候选观察、正式 0 票。\n")
    split = eligible_dates[int(len(eligible_dates) * 0.70)]
    sessions = pd.DatetimeIndex(prices.index).tz_localize(None).normalize().unique().sort_values()
    panel = study.add_cohorts(panel, sessions, split)
    discovery = study.summarize(panel, "discovery")
    validation = study.summarize(panel, "validation")
    meta = flow.groupby("ticker").date.agg(["min", "max", "count"])
    max_date = pd.to_datetime(flow.date).max().date()
    min_date = pd.to_datetime(flow.date).min().date()
    lines = [
        "# 拆单资金进入主力分数研究（任务 41）", "",
        "新候选保持观察、正式 0 票；本报告不更改正式模型。", "",
        "## 预注册比较", "",
        "只用 `data/flow/*.csv` 同时具备的逐日“大单净买、拆单净买、成交额”；三个特征统一为过去 5 个交易日净买额除以截至 t 日过去 20 个交易日成交额。基准为大单净买，候选分别为拆单净买、两者相加。信号在 t 收盘形成，次日开盘进入，第 5 个后续交易日开盘退出；双边单边成本各 0.10%。结果为相对同日可用研究池等权超额。", "",
        "发现/验证按有资金覆盖的有效日期 70/30 切分，并用 `split_cohorts` 按真实入场、退出交易日剔除跨界样本。报告每日横截面 Rank IC、五分位超额、顶底五分位差；Newey–West 滞后 4。p 值为正态近似双尾。只在验证期相对基准增量为正且 p<0.01 时才建议修改资金分。", "",
        "## 覆盖", "",
        f"资金 CSV：{len(meta)} 只；{min_date} 至 {max_date}；共 {len(flow):,} 行，单只中位覆盖 {int(meta['count'].median())} 日。价格面板：Alpaca SIP 至 {prices.index.max().date()}；有效特征/标签观察 {len(panel):,}。资金 CSV 覆盖约一年且个股覆盖不齐，故不是全周期历史验证。价格资产与清单校验：{snapshots.get('价格资产清单校验', '未核验')}。", "",
        f"发现/验证切点：{split.date()}；切分后行数 {discovery['rows']:,} / {validation['rows']:,}，有效日期 {discovery['dates']} / {validation['dates']}。", "",
        "## 发现期", "",
        "| 特征 | 日均 Rank IC | IC NW-t / p | 五分位顶减底超额 | 差 NW-t / p | Q1 → Q5 日均超额 |", "|---|---:|---:|---:|---:|---|",
    ]
    for key, label in (("large_only", "大单（基准）"), ("split_only", "拆单"), ("combined", "大单+拆单")):
        r = discovery["factors"][key]
        bins = " → ".join(_fmt(r["quintiles"][str(i)], True) for i in range(1, 6))
        lines.append(f"| {label} | {_fmt(r['ic_mean'])} | {_fmt(r['ic_t'])} / {r['ic_p']:.4g} | {_fmt(r['spread_mean'], True)} | {_fmt(r['spread_t'])} / {r['spread_p']:.4g} | {bins} |")
    lines += ["", "## 验证期（未参与规则选择）", "",
              "| 特征 | 日均 Rank IC | IC NW-t / p | 五分位顶减底超额 | 差 NW-t / p | 对大单基准的 IC 增量（p） | 对大单基准的顶底差增量（p） |",
              "|---|---:|---:|---:|---:|---:|---:|"]
    for key, label in (("large_only", "大单（基准）"), ("split_only", "拆单"), ("combined", "大单+拆单")):
        r = validation["factors"][key]
        lines.append(f"| {label} | {_fmt(r['ic_mean'])} | {_fmt(r['ic_t'])} / {r['ic_p']:.4g} | {_fmt(r['spread_mean'], True)} | {_fmt(r['spread_t'])} / {r['spread_p']:.4g} | {_fmt(r.get('ic_increment', np.nan))} ({r.get('ic_increment_p', np.nan):.4g}) | {_fmt(r.get('spread_increment', np.nan), True)} ({r.get('spread_increment_p', np.nan):.4g}) |")
    winners = []
    for key, name in (("split_only", "拆单"), ("combined", "大单+拆单")):
        r = validation["factors"][key]
        if r.get("ic_increment", -np.inf) > 0 and r.get("ic_increment_p", 1) < .01 and r.get("spread_increment", -np.inf) > 0 and r.get("spread_increment_p", 1) < .01:
            winners.append(name)
    conclusion = "留下候选并建议另行审核资金分变更：" + "、".join(winners) if winners else "删掉正式计分提案（候选可保留观察）；没有候选同时满足验证期 IC 与顶底差增量为正且 p<0.01。"
    lines += ["", "## 建议", "", conclusion, "", "## 可复现输入 SHA-256", "", "| 输入 | SHA-256 |", "|---|---|"]
    lines += [f"| {name} | {digest} |" for name, digest in snapshots.items()]
    lines += ["", "代码版本：运行时 Git HEAD；随机种子：不适用（无随机抽样）；正式权重保持不变。不构成投资建议。", ""]
    return "\n".join(lines)


def main() -> None:
    prices_path = ROOT / "data_cache/prices_alpaca.pkl"
    if not prices_path.is_file():
        raise SystemExit("缺少 data_cache/prices_alpaca.pkl；运行 scripts/fetch_price_cache.py alpaca")
    cache = pd.read_pickle(prices_path)
    meta = cache.get("metadata", {})
    if meta.get("source") != "alpaca" or meta.get("feed") != "SIP":
        raise ValueError("必须使用 Alpaca SIP 单源价格")
    prices = cache["prices"]["Open"]
    sessions = pd.DatetimeIndex(prices.index).tz_localize(None).normalize().unique().sort_values()
    flow = _flows(ROOT / "data/flow")
    factors = study.build_factors(flow, sessions)
    manifest_path = ROOT / "data/prices_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    expected = manifest.get("files", {}).get("alpaca", {}).get("sha256_unzipped")
    actual = _sha(prices_path)
    check = f"{'匹配' if expected and actual == expected else '不匹配/缺少清单值'}（清单 {expected or '—'}；实测 {actual}）"
    snapshots = {"prices_alpaca.pkl": actual, "data/flow/*.csv": _sha(ROOT / "data/flow"),
                 "prices_manifest.json": _sha(manifest_path), "价格资产清单校验": check}
    report = _report(factors, prices, flow, snapshots)
    out = ROOT / "backtests/拆单资金.md"
    out.write_text(report, encoding="utf-8")
    print(f"报告：{out}；资金证券 {flow.ticker.nunique()}；数据日期 {flow.date.min()}–{flow.date.max()}；分组及增量分析完成。")


if __name__ == "__main__":
    main()

