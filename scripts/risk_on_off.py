"""Risk On / Risk Off 仪表盘（大盘风险偏好）。

每天收盘后：9 项指标各打 +1 / 0 / −1，合计 −9…+9：
  ≥ +4 → Risk On；≤ −4 → Risk Off；其余 → 中性。
输出：
  shared/RiskOnOff.md          今日状态 + 每项打分 + 历史检验（📐）
  data/risk_on_off.csv         2017 起每日分项与总分（只用 t 日收盘前可得数据）
历史检验：信号 t 日收盘 → t+1 开盘入场，SPY 之后 20 / 60 个交易日收益（单边 0.10% 成本），
按状态分组，与全部日子比较，Newey–West t。观察 0 票。
注意：广度用当前流动性前 500 只（非时点成分，有幸存者偏差），检验时另报不含广度的版本。
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from quant_lab.backtest_utils import newey_west_t  # noqa: E402

KL = ROOT / "data" / "kline"
OUT_MD = ROOT / "shared" / "RiskOnOff.md"
OUT_CSV = ROOT / "data" / "risk_on_off.csv"
COST = 0.001
ON, OFF = 4, -4

ITEMS = [
    ("trend_spy", "趋势", "SPY 在 200 日线之上"),
    ("trend_qqq", "趋势", "QQQ 在 200 日线之上"),
    ("vix_level", "恐慌", "VIX < 20（> 25 记 −1）"),
    ("vix_term", "恐慌", "VIX/VIX3M < 1（期限结构正常）"),
    ("breadth", "广度", "站上 50 日线股票 > 60%（< 40% 记 −1）"),
    ("iwm_spy", "风险偏好", "小盘/大盘 IWM/SPY 高于 50 日均"),
    ("hyg_ief", "风险偏好", "高收益债/国债 HYG/IEF 高于 50 日均"),
    ("xly_xlp", "风险偏好", "可选/必需消费 XLY/XLP 高于 50 日均"),
    ("smh_spy", "风险偏好", "半导体/大盘 SMH/SPY 高于 50 日均"),
]


def kline(t: str) -> pd.DataFrame:
    d = pd.read_csv(KL / f"{t}.csv", index_col=0, parse_dates=True)
    return d[~d.index.duplicated(keep="last")].sort_index()


def sign(cond_pos: pd.Series, cond_neg: pd.Series | None = None) -> pd.Series:
    s = pd.Series(np.where(cond_pos, 1, -1 if cond_neg is None else 0), index=cond_pos.index, dtype=float)
    if cond_neg is not None:
        s[cond_neg] = -1
    return s


def ratio_item(a: pd.Series, b: pd.Series) -> pd.Series:
    r = (a / b).dropna()
    m = r.rolling(50).mean()
    return sign(r > m).where(m.notna())


def vix_history() -> pd.DataFrame:
    frames = []
    for name in ("vix_family_long.csv", "vol_family.csv"):
        p = ROOT / "data" / "macro" / name
        if p.exists():
            d = pd.read_csv(p, index_col=0, parse_dates=True)
            frames.append(d[[c for c in ("VIX", "VIX3M") if c in d]])
    if not frames:
        return pd.DataFrame(columns=["VIX", "VIX3M"])
    v = pd.concat(frames)
    return v[~v.index.duplicated(keep="last")].sort_index()


def breadth(idx: pd.DatetimeIndex, n: int = 500) -> pd.Series:
    uni = pd.read_csv(ROOT / "data" / "universe_liquid.csv")["代码"].head(n)
    above, valid = None, None
    for t in uni:
        p = KL / f"{t}.csv"
        if not p.exists():
            continue
        c = pd.read_csv(p, index_col=0, parse_dates=True, usecols=[0, 4]).iloc[:, 0]
        c = c[~c.index.duplicated(keep="last")].reindex(idx)
        m = c.rolling(50, min_periods=50).mean()
        a = (c > m).astype(float).where(m.notna())
        above = a.fillna(0) if above is None else above + a.fillna(0)
        valid = a.notna().astype(float) if valid is None else valid + a.notna().astype(float)
    return (above / valid * 100).where(valid >= 50)


def build() -> pd.DataFrame:
    px = {t: kline(t) for t in ("SPY", "QQQ", "IWM", "HYG", "IEF", "XLY", "XLP", "SMH")}
    idx = px["SPY"].index
    c = {t: d["Close"].reindex(idx) for t, d in px.items()}
    f = pd.DataFrame(index=idx)
    for t in ("SPY", "QQQ"):
        m = c[t].rolling(200).mean()
        f[f"trend_{t.lower()}"] = sign(c[t] > m).where(m.notna())
    v = vix_history().reindex(idx).ffill(limit=3)
    f["vix_level"] = sign(v["VIX"] < 20, v["VIX"] > 25).where(v["VIX"].notna())
    f["vix_term"] = sign(v["VIX"] / v["VIX3M"] < 1).where(v["VIX3M"].notna())
    f["breadth_pct"] = breadth(idx)
    f["breadth"] = sign(f["breadth_pct"] > 60, f["breadth_pct"] < 40).where(f["breadth_pct"].notna())
    for a, b in (("IWM", "SPY"), ("HYG", "IEF"), ("XLY", "XLP"), ("SMH", "SPY")):
        f[f"{a.lower()}_{b.lower()}"] = ratio_item(c[a], c[b]).reindex(idx)
    keys = [k for k, _, _ in ITEMS]
    f["score"] = f[keys].sum(axis=1, min_count=7)
    f["score_ex_breadth"] = f[[k for k in keys if k != "breadth"]].sum(axis=1, min_count=6)
    f["state"] = np.select([f["score"] >= ON, f["score"] <= OFF], ["Risk On", "Risk Off"], "中性")
    f.loc[f["score"].isna(), "state"] = ""
    # 前瞻收益：t+1 开盘 → t+1+h 开盘（检验用，不进入当日打分）
    o = px["SPY"]["Open"].reindex(idx)
    for h in (20, 60):
        f[f"fwd{h}"] = o.shift(-1 - h) / o.shift(-1) - 1 - 2 * COST
    r1 = o.shift(-2) / o.shift(-1) - 1  # t+1 开盘 → t+2 开盘（择时用）
    f["r1"] = r1
    f["fwd_vol20"] = r1[::-1].rolling(20).std()[::-1] * np.sqrt(252)
    f.index.name = "date"
    return f.loc["2017-01-01":]


def evaluate(f: pd.DataFrame, col: str = "score") -> list[str]:
    st = np.select([f[col] >= ON, f[col] <= OFF], ["Risk On", "Risk Off"], "中性")
    lines = ["| 状态 | 天数 | 占比 | SPY 20 日 | 超额 | NW t | SPY 60 日 | 超额 | NW t |", "|---|---|---|---|---|---|---|---|---|"]
    base = {h: f[f"fwd{h}"].dropna() for h in (20, 60)}
    for s in ("Risk On", "中性", "Risk Off"):
        m = (st == s) & f[col].notna()
        cells = [s, str(int(m.sum())), f"{m.mean():.0%}"]
        for h in (20, 60):
            r = f.loc[m, f"fwd{h}"].dropna()
            if len(r) < 30:
                cells += ["—", "—", "—"]
                continue
            ex = r - base[h].mean()
            cells += [f"{r.mean():+.2%}", f"{ex.mean():+.2%}", f"{newey_west_t(ex, h):.2f}"]
        lines.append("| " + " | ".join(cells) + " |")
    return lines


def timing(f: pd.DataFrame) -> list[str]:
    """择时：状态在 t 收盘决定，t+1 开盘持有 / 空仓；换仓收单边 0.10%。对比买入持有。"""
    d = f.dropna(subset=["score", "r1"])
    rows = ["| 策略 | 年化 | 年化波动 | Sharpe | 最大回撤 | 持仓时间 |", "|---|---|---|---|---|---|"]
    rules = {"买入持有 SPY": pd.Series(1.0, d.index),
             "非 Risk Off 才持有": (d["state"] != "Risk Off").astype(float),
             "只在 Risk On 持有": (d["state"] == "Risk On").astype(float)}
    for name, pos in rules.items():
        ret = pos * d["r1"] - pos.diff().abs().fillna(0) * COST
        eq = (1 + ret).cumprod()
        yrs = len(ret) / 252
        ann = eq.iloc[-1] ** (1 / yrs) - 1
        vol = ret.std() * np.sqrt(252)
        dd = (eq / eq.cummax() - 1).min()
        rows.append(f"| {name} | {ann:+.1%} | {vol:.1%} | {ann / vol if vol else 0:.2f} | {dd:.1%} | {pos.mean():.0%} |")
    return rows


def vol_table(f: pd.DataFrame) -> list[str]:
    rows = ["| 状态 | 之后 20 日年化波动（中位数） |", "|---|---|"]
    for s in ("Risk On", "中性", "Risk Off"):
        v = f.loc[f["state"] == s, "fwd_vol20"].dropna()
        rows.append(f"| {s} | {v.median():.1%} |")
    return rows


def render(f: pd.DataFrame) -> str:
    last = f.dropna(subset=["score"]).iloc[-1]
    d = last.name
    icon = {"Risk On": "🟢", "Risk Off": "🔴", "中性": "🟡"}[last["state"]]
    mark = {1: "✅ +1", 0: "➖ 0", -1: "❌ −1"}
    prev = f.dropna(subset=["score"])["score"]
    chg = prev.iloc[-1] - prev.iloc[-6] if len(prev) > 5 else np.nan
    out = [f"# Risk On / Risk Off 仪表盘（{d:%Y-%m-%d} 收盘）", "",
           f"## {icon} **{last['state']}**　总分 {last['score']:+.0f} / 9（5 日前 {prev.iloc[-6]:+.0f}，变化 {chg:+.0f}）", "",
           f"规则：≥ +{ON} Risk On，≤ {OFF} Risk Off，其余中性。Risk On 适合 Trend Following（右侧）加仓；Risk Off 只做 Mean Reversion（左侧）轻仓。", "",
           "| 类别 | 指标 | 打分 |", "|---|---|---|"]
    for k, cat, name in ITEMS:
        val = last.get(k)
        extra = f"（{last['breadth_pct']:.0f}%）" if k == "breadth" and pd.notna(last.get("breadth_pct")) else ""
        out.append(f"| {cat} | {name}{extra} | {mark.get(int(val), '无数据') if pd.notna(val) else '无数据'} |")
    out += ["", "## 📐 历史检验（2017 起，t 收盘信号 → t+1 开盘，单边 0.10%，相对全部日子的超额，Newey–West t）", ""]
    out += evaluate(f)
    out += ["", "不含广度（广度用当前名单，有幸存者偏差）：", ""]
    out += evaluate(f, "score_ex_breadth")
    out += ["", "### 风险：之后的波动", ""] + vol_table(f)
    out += ["", "### 择时（状态决定持有 / 空仓，含换仓成本）", ""] + timing(f)
    out += ["", "💭 观察 0 票：未达到统一标准前不进正式评分；历史统计不代表未来。", "", "不构成投资建议。", ""]
    return "\n".join(out)


def main() -> int:
    f = build()
    keep = [k for k, _, _ in ITEMS] + ["breadth_pct", "score", "score_ex_breadth", "state"]
    f[keep].round(2).to_csv(OUT_CSV)
    OUT_MD.write_text(render(f), encoding="utf-8")
    last = f.dropna(subset=["score"]).iloc[-1]
    print(f"{last.name:%Y-%m-%d} {last['state']} {last['score']:+.0f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
